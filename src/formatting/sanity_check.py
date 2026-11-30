from __future__ import annotations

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

    sys_text = ""
    user_text = ""
    asst_text = ""
    for msg in conversations:
        role = msg.get("from") or msg.get("role")
        val = str(msg.get("value") if "value" in msg else msg.get("content", ""))
        if role == "system":
            sys_text = val
        elif role in ("human", "user"):
            user_text = val
        elif role in ("gpt", "assistant"):
            asst_text = val

    if not user_text or not asst_text:
        raise SanityCheckError("Conversation missing required human/user or gpt/assistant turn")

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
        "duplicate_bos_count": dup_bos_count,
        "prompt_mask_rate": round(prompt_mask_ok / len(rows), 4),
        "im_end_supervised_rate": round(im_end_supervised_ok / len(rows), 4),
        "p50_tokens": round(p50, 1),
        "p95_tokens": round(p95, 1),
        "p99_tokens": round(p99, 1),
        "max_tokens": max_len,
        "truncated_count": truncated_count,
        "truncation_rate": round(trunc_rate, 4),
    }


def write_sanity_check_report(
    report_path: Path,
    results: list[dict[str, Any]],
    recommended_max_steps: int,
    max_seq_len: int = 2048,
    max_truncation_rate: float = 0.02,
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
            f"- **同 Token 预算对齐建议统一 `max_steps`**（`Exp 1'` / `Exp 2a` / `Exp 2b`，`packing=true, cutoff_len={max_seq_len}, eff_bs=16, 3 epochs`）：**`{recommended_max_steps}`**",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
