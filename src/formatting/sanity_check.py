from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class SanityCheckError(RuntimeError):
    """Raised when any blocking token-level SFT sanity check invariant fails."""


class TokenizerLike(Protocol):
    bos_token_id: int | None
    eos_token_id: int | None

    def convert_tokens_to_ids(self, token: str) -> int: ...
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass
class SanityCheckConfig:
    max_seq_len: int = 2048
    max_truncation_rate: float = 0.02
    im_start_token: str = "<|im_start|>"
    im_end_token: str = "<|im_end|>"
    enforce_length_gate: bool = True


@dataclass
class TokenizedChatML:
    input_ids: list[int]
    labels: list[int]
    prompt_len: int
    im_start_id: int
    im_end_id: int
    assistant_im_end_index: int
    n_im_start: int = 3
    n_im_end: int = 3


def build_chatml_ids_and_labels(
    conversations: list[dict[str, str]],
    tokenizer: TokenizerLike,
    im_start_token: str = "<|im_start|>",
    im_end_token: str = "<|im_end|>",
) -> TokenizedChatML:
    im_start_ids = tokenizer.encode(im_start_token, add_special_tokens=False)
    im_end_ids = tokenizer.encode(im_end_token, add_special_tokens=False)
    if len(im_start_ids) != 1 or len(im_end_ids) != 1:
        raise SanityCheckError(
            f"Special tokens must encode to single atomic IDs: im_start={im_start_ids}, im_end={im_end_ids}"
        )
    im_start_id = im_start_ids[0]
    im_end_id = im_end_ids[0]

    sys_turns = 0
    user_turns = 0
    asst_turns = 0
    sys_text = ""
    user_text = ""
    asst_text = ""
    for msg in conversations:
        role = msg.get("from") or msg.get("role")
        val = str(msg.get("value") if "value" in msg else msg.get("content", ""))
        if role == "system":
            sys_turns += 1
            sys_text = val
        elif role in ("human", "user"):
            user_turns += 1
            user_text = val
        elif role in ("gpt", "assistant"):
            asst_turns += 1
            asst_text = val
        else:
            raise SanityCheckError(f"Unsupported conversation role {role!r}; expected system/human/gpt")

    if sys_turns > 1 or user_turns != 1 or asst_turns != 1:
        raise SanityCheckError(
            f"Single-turn ChatML contract violated (system={sys_turns}, user={user_turns}, assistant={asst_turns})"
        )

    if not user_text or not asst_text:
        raise SanityCheckError("Conversation missing required human/user or gpt/assistant turn")
    if not asst_text.strip():
        raise SanityCheckError("Assistant turn is empty; there is nothing to supervise")

    # ChatML injection: a control token inside message *content* silently re-frames the dialogue
    # (the model is then trained to open a new turn on command). Both the literal string and the
    # token-id count below are checked, because the string can arrive split across chunks.
    for role, text in (("system", sys_text), ("user", user_text), ("assistant", asst_text)):
        if im_start_token in text or im_end_token in text:
            raise SanityCheckError(
                f"ChatML control token injected into {role} content; refusing to train on a re-framed dialogue"
            )

    prefix = (
        f"{im_start_token}system\n{sys_text}{im_end_token}\n"
        f"{im_start_token}user\n{user_text}{im_end_token}\n"
        f"{im_start_token}assistant\n"
    )
    answer_body = f"{asst_text}{im_end_token}"
    trailing_nl = "\n"

    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    body_ids = tokenizer.encode(answer_body, add_special_tokens=False)
    nl_ids = tokenizer.encode(trailing_nl, add_special_tokens=False)

    if not body_ids or body_ids[-1] != im_end_id:
        raise SanityCheckError(f"Assistant turn does not end with atomic {im_end_token} token (id={im_end_id})")

    # Structural audit: system/user/assistant turns must produce exactly 3 <|im_start|> and 3
    # <|im_end|> ids. Anything more means content contributed control tokens that the string check
    # above did not see (e.g. a different unicode form of the same token).
    n_prefix_start = prefix_ids.count(im_start_id)
    n_prefix_end = prefix_ids.count(im_end_id)
    n_body_end = body_ids.count(im_end_id)
    if (n_prefix_start, n_prefix_end, n_body_end) != (3, 2, 1):
        raise SanityCheckError(
            "ChatML structure audit failed: expected (im_start, prefix im_end, answer im_end) == (3, 2, 1), "
            f"got ({n_prefix_start}, {n_prefix_end}, {n_body_end}). Content likely carries control tokens."
        )

    input_ids = prefix_ids + body_ids + nl_ids
    labels = [-100] * len(prefix_ids) + list(body_ids) + [-100] * len(nl_ids)
    assistant_im_end_idx = len(prefix_ids) + len(body_ids) - 1

    return TokenizedChatML(
        input_ids=input_ids,
        labels=labels,
        prompt_len=len(prefix_ids),
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        assistant_im_end_index=assistant_im_end_idx,
        n_im_start=n_prefix_start,
        n_im_end=n_prefix_end + n_body_end,
    )


def run_blocking_sanity_check(
    arm_name: str,
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    config: SanityCheckConfig | None = None,
) -> dict[str, Any]:
    cfg = config or SanityCheckConfig()
    if not rows:
        raise SanityCheckError(f"[{arm_name}] Empty dataset cannot pass sanity check")

    lengths: list[int] = []
    dup_bos_count = 0
    prompt_mask_ok = 0
    im_end_supervised_ok = 0
    truncated_count = 0
    label_len_mismatch = 0
    non_contiguous_span = 0

    for row in rows:
        item = build_chatml_ids_and_labels(
            row["conversations"],
            tokenizer=tokenizer,
            im_start_token=cfg.im_start_token,
            im_end_token=cfg.im_end_token,
        )
        ids = item.input_ids
        lbs = item.labels
        lengths.append(len(ids))

        # Labels must be positionally aligned with input_ids: after packing/truncation a shifted mask
        # silently trains on the prompt while looking fine in aggregate.
        if len(lbs) != len(ids):
            label_len_mismatch += 1
            continue
        supervised = [i for i, y in enumerate(lbs) if y != -100]
        expected_span = list(range(item.prompt_len, item.assistant_im_end_index + 1))
        if supervised != expected_span:
            non_contiguous_span += 1

        bos_id = getattr(tokenizer, "bos_token_id", None)
        has_dup_bos = (bos_id is not None and len(ids) >= 2 and ids[0] == bos_id and ids[1] == bos_id) or (
            len(ids) >= 2 and ids[0] == item.im_start_id and ids[1] == item.im_start_id
        )
        if has_dup_bos:
            dup_bos_count += 1

        if all(x == -100 for x in lbs[: item.prompt_len]):
            prompt_mask_ok += 1

        if (
            ids[item.assistant_im_end_index] == item.im_end_id
            and lbs[item.assistant_im_end_index] == item.im_end_id
            and lbs[item.assistant_im_end_index] != -100
        ):
            im_end_supervised_ok += 1

        if len(ids) > cfg.max_seq_len:
            truncated_count += 1

    arr = np.asarray(lengths, dtype=np.int64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_len = int(arr.max())
    trunc_rate = truncated_count / len(rows)

    failures: list[str] = []
    if label_len_mismatch > 0:
        failures.append(f"labels length != input_ids length in {label_len_mismatch} rows")
    if non_contiguous_span > 0:
        failures.append(
            f"Supervised span is not exactly [prompt_len, answer im_end] in {non_contiguous_span} rows "
            "(prompt leakage or lost supervision)"
        )
    if dup_bos_count > 0:
        failures.append(f"Duplicate BOS/im_start detected in {dup_bos_count} rows")
    if prompt_mask_ok != len(rows):
        failures.append(f"Prompt loss mask failed in {len(rows) - prompt_mask_ok} rows")
    if im_end_supervised_ok != len(rows):
        failures.append(f"<|im_end|> EOS supervision missing in {len(rows) - im_end_supervised_ok} rows")
    if cfg.enforce_length_gate and p99 > cfg.max_seq_len:
        failures.append(f"P99 length {p99:.1f} exceeds max_seq_len {cfg.max_seq_len}")
    if cfg.enforce_length_gate and trunc_rate > cfg.max_truncation_rate:
        failures.append(f"Truncation rate {trunc_rate:.2%} exceeds limit {cfg.max_truncation_rate:.2%}")

    if failures:
        raise SanityCheckError(f"[{arm_name}] Blocking sanity check FAILED: " + "; ".join(failures))

    return {
        "arm": arm_name,
        "passed": True,
        "count": len(rows),
        "total_tokens": int(sum(lengths)),
        "duplicate_bos_count": dup_bos_count,
        "prompt_mask_rate": round(prompt_mask_ok / len(rows), 4),
        "im_end_supervised_rate": round(im_end_supervised_ok / len(rows), 4),
        "p50_tokens": round(p50, 1),
        "p95_tokens": round(p95, 1),
        "p99_tokens": round(p99, 1),
        "max_tokens": max_len,
        "truncated_count": truncated_count,
        "truncation_rate": round(trunc_rate, 4),
        "label_len_mismatch": label_len_mismatch,
        "non_contiguous_span": non_contiguous_span,
        "chatml_im_start_count": 3,
        "chatml_im_end_count": 3,
    }



def _budget_lines(
    results: list[dict[str, Any]],
    recommended_max_steps: int,
    configured_max_steps: int | None,
    cutoff_len: int | None,
    effective_batch_size: int | None,
    target_epochs: float | None,
) -> list[str]:
    """Report the budget the arms actually run, not just the target-epochs derivation."""
    fallback = [
        "- **同 Token 预算对齐建议统一 `max_steps`**："
        f"**`{recommended_max_steps}`**"
        + (
            f"（`packing=true, cutoff_len={cutoff_len}, eff_bs={effective_batch_size}, "
            f"target_epochs={target_epochs}`）"
            if cutoff_len is not None and effective_batch_size is not None and target_epochs is not None
            else "（预算参数未传入，步数按 token 总量推导）"
        ),
        "",
        (
            "> 说明：报告中的“epoch 数”由 `total_tokens / (cutoff_len * eff_bs)` 推出，"
            "不是固定值；实际训练步数以各 `train_configs/*.yaml` 的 `max_steps` 为准。"
        ),
    ]
    if configured_max_steps is None or not cutoff_len or not effective_batch_size:
        return fallback
    budget = int(configured_max_steps) * int(cutoff_len) * int(effective_batch_size)
    out = [
        (
            "- **四臂统一训练预算**："
            f"`max_steps={configured_max_steps}`、`eff_bs={effective_batch_size}`、`cutoff_len={cutoff_len}`、"
            f"`packing=true` → 每臂 "
            f"`{configured_max_steps} x {effective_batch_size} x {cutoff_len}` = **{budget:,} token**，"
            "四个臂吃进同样多的 token，数据构成是唯一变量。"
        ),
        "",
        "| 实验臂 | packing 后每 epoch 步数 | 统一预算下的等效 epoch |",
        "| :--- | ---: | ---: |",
    ]
    for r in results:
        total = r.get("total_tokens")
        if not total:
            continue
        blocks = int(total) // int(cutoff_len)
        steps_per_epoch = max(1, math.ceil(blocks / int(effective_batch_size)))
        out.append(
            f"| `{r['arm']}` | {steps_per_epoch} | {int(configured_max_steps) / steps_per_epoch:.2f} |"
        )
    out.append("")
    if target_epochs is not None:
        out.append(
            f"> 推导用的 `target_epochs={target_epochs}` 只决定下面的“建议步数”参考值"
            f"（**{recommended_max_steps}**），四个臂实际都跑 `configs/experiments.yaml` 里钉住的 "
            f"`unified_max_steps={configured_max_steps}`；等效 epoch 因此各臂不同（见上表），"
            "这是等 token 预算而非等 epoch 的结果。"
        )
    else:
        out.append(
            f"> 四个臂实际都跑 `unified_max_steps={configured_max_steps}`；"
            "等效 epoch 因此各臂不同（见上表），这是等 token 预算而非等 epoch 的结果。"
        )
    return out


def write_sanity_check_report(
    report_path: Path,
    results: list[dict[str, Any]],
    recommended_max_steps: int,
    max_seq_len: int = 2048,
    max_truncation_rate: float = 0.02,
    cutoff_len: int | None = None,
    effective_batch_size: int | None = None,
    target_epochs: float | None = None,
    configured_max_steps: int | None = None,
) -> Path:
    lines = [
        "# Stage 3a 入训前 Token 级 Sanity Check 体检报告\n",
        (
            f"> 校验基座：`Qwen/Qwen3-4B-Base` | 模板：非思考 ChatML (`template: qwen`) | "
            f"阻断条件：无重复 BOS、Prompt Loss Mask=`-100`、`<|im_end|>` 单 Token 监督、"
            f"`P99 <= {max_seq_len}` 且截断率 `< {max_truncation_rate:.0%}`。\n"
        ),
        "| 实验臂 | 样本数 | 重复 BOS | Prompt Mask (`-100`) | `<|im_end|>` 监督 | P50 / P95 / P99 (tokens) | 截断数 (截断率) | 状态 |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['arm']}` | {r['count']} | {r['duplicate_bos_count']} | {r['prompt_mask_rate']:.2%} | "
            f"{r['im_end_supervised_rate']:.2%} | {r['p50_tokens']:.0f} / {r['p95_tokens']:.0f} / {r['p99_tokens']:.0f} | "
            f"{r['truncated_count']} ({r['truncation_rate']:.2%}) | PASS |"
        )
    lines.extend(
        [
            "",
            *_budget_lines(
                results=results,
                recommended_max_steps=recommended_max_steps,
                configured_max_steps=configured_max_steps,
                cutoff_len=cutoff_len,
                effective_batch_size=effective_batch_size,
                target_epochs=target_epochs,
            ),
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
