"""Export the base model with the same non-thinking ChatML tokenizer the trained arms use.

Why this exists: the Exp 0 anchor used to be evaluated straight from `Qwen/Qwen3-4B-Base`, whose
tokenizer ships a *thinking* chat template, with `evalplus --force-base-prompt` to strip it. Every
other arm was evaluated with the no-think ChatML template. The anchor was therefore measured under
a different protocol than the arms it anchors — exactly the kind of difference that makes a "Δ from
SFT" number uninterpretable.

This writes a directory containing:
    * the base weights and config (symlinked from the HF cache, no copy),
    * `tokenizer.json` / `tokenizer_config.json` with the no-think ChatML template,
      eos=<|im_end|>, pad=<|endoftext|>.

The pipeline then evaluates `checkpoints/exp0_base_nothink` with the exact same commands as every
trained arm, and `--force-base-prompt` disappears from the protocol.

Caveat worth stating in the report: the base model was never trained on this template, so its
in-context formatting compliance is lower than the arms'. That is a real property of the anchor, not
an artefact of the harness.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DONE_MARKER = ".done"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")
# Files this script owns; everything else is taken from the base snapshot.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
)


def _resolve_snapshot(model_path: str) -> Path:
    local = Path(model_path)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_path))


def _link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
        return "symlink"
    except (OSError, NotImplementedError, AttributeError):
        shutil.copy2(src, dst)
        return "copy"


def init_chatml_special_token_embeddings(
    output_dir: Path,
    tokenizer: Any,
    seed: int = 42,
) -> dict[str, Any]:
    """Initialize `<|im_start|>` and `<|im_end|>` embeddings in the exported checkpoint.

    In `Qwen/Qwen3-4B-Base`, `<|im_start|>` (151644) and `<|im_end|>` (151645) are unused
    placeholder rows with tiny norm (~0.357 vs ~1.223 for `<|endoftext|>`) and near-identical
    direction (cos ~ 1.0, aligned with the vocab mean vector). With LoRA freezing `embed_tokens`
    and `lm_head` (`tie_word_embeddings=True`), those logits cannot beat thousands of rare
    high-norm tokens, causing SFT/RL generations to ignore `<|im_end|>` and run to max tokens.

    Writing orthogonal normal-scale vectors into the exported base snapshot before SFT keeps
    `tie_word_embeddings=True` intact across LoRA training, `merge_lora.py`, and vLLM.
    """
    import json
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    im_start_id = int(tokenizer.convert_tokens_to_ids("<|im_start|>"))
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    endoftext_id = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    if min(im_start_id, im_end_id, endoftext_id) < 0:
        raise SystemExit(
            f"[exp0] missing required special token id: im_start={im_start_id}, "
            f"im_end={im_end_id}, endoftext={endoftext_id}"
        )
    if len({im_start_id, im_end_id, endoftext_id}) != 3:
        raise SystemExit(
            f"[exp0] special token ids must be distinct: im_start={im_start_id}, "
            f"im_end={im_end_id}, endoftext={endoftext_id}"
        )

    index_path = output_dir / "model.safetensors.index.json"
    single_path = output_dir / "model.safetensors"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        if "lm_head.weight" in weight_map:
            raise SystemExit(
                "[exp0] unexpected separate lm_head.weight in index; expected tie_word_embeddings=True"
            )
        shard_name = weight_map.get("model.embed_tokens.weight")
        if not shard_name:
            raise SystemExit("[exp0] model.embed_tokens.weight missing from model.safetensors.index.json")
        shard_path = output_dir / shard_name
    elif single_path.exists():
        shard_path = single_path
    else:
        raise SystemExit(f"[exp0] no safetensors weights found in {output_dir} for embedding init")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        if "lm_head.weight" in f.keys():
            raise SystemExit(
                "[exp0] unexpected separate lm_head.weight in safetensors; expected tie_word_embeddings=True"
            )
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    if "model.embed_tokens.weight" not in tensors:
        raise SystemExit(f"[exp0] model.embed_tokens.weight not found in {shard_path.name}")

    orig_w = tensors["model.embed_tokens.weight"]
    vocab_size, hidden_dim = orig_w.shape
    if max(im_start_id, im_end_id, endoftext_id) >= vocab_size:
        raise SystemExit(
            f"[exp0] special token id >= vocab_size ({vocab_size}): "
            f"{im_start_id}, {im_end_id}, {endoftext_id}"
        )

    E = orig_w.float()
    ref_norm = float(E[endoftext_id].norm())
    if ref_norm <= 0.0:
        row_norms = E.norm(dim=1)
        positive = row_norms[row_norms > 0]
        ref_norm = float(positive.mean()) if positive.numel() > 0 else 1.0

    # Orthogonalize against <|endoftext|> and the vocab mean vector (shared anisotropy direction).
    basis_vecs = []
    for vec in (E[endoftext_id], E.mean(dim=0)):
        if float(vec.norm()) > 1e-8:
            basis_vecs.append(vec / vec.norm())

    gen = torch.Generator().manual_seed(int(seed))
    candidates: list[torch.Tensor] = []
    for _ in range(2):
        v = torch.randn(hidden_dim, generator=gen, dtype=torch.float32)
        for b in basis_vecs:
            v = v - (v @ b) * b
        for prev in candidates:
            p = prev / prev.norm()
            v = v - (v @ p) * p
        v_norm = float(v.norm())
        if v_norm <= 1e-8:
            raise SystemExit("[exp0] orthogonal candidate collapsed to zero; check hidden_dim")
        candidates.append((v / v_norm) * ref_norm)

    orig_w = orig_w.clone()
    orig_w[im_start_id] = candidates[0].to(orig_w.dtype)
    orig_w[im_end_id] = candidates[1].to(orig_w.dtype)
    tensors["model.embed_tokens.weight"] = orig_w

    # Break symlink before saving so we never overwrite the HuggingFace cache.
    shard_path.unlink(missing_ok=True)
    save_file(tensors, str(shard_path), metadata=metadata or None)

    E_after = orig_w.float()
    def _rank_stats(tid: int) -> dict[str, float | int]:
        v = E_after[tid]
        dots = E_after @ v
        self_dot = float(dots[tid])
        other_dots = torch.cat([dots[:tid], dots[tid + 1 :]]) if tid + 1 < vocab_size else dots[:tid]
        max_other = float(other_dots.max()) if other_dots.numel() > 0 else float("-inf")
        higher_count = int((other_dots >= self_dot).sum()) if other_dots.numel() > 0 else 0
        return {
            "norm": round(float(v.norm()), 5),
            "self_dot": round(self_dot, 5),
            "max_other_dot": round(max_other, 5),
            "higher_other_count": higher_count,
        }

    start_stats = _rank_stats(im_start_id)
    end_stats = _rank_stats(im_end_id)
    cos_pair = float(torch.nn.functional.cosine_similarity(E_after[im_start_id : im_start_id + 1], E_after[im_end_id : im_end_id + 1]))
    if hidden_dim >= 32 and (start_stats["higher_other_count"] > 0 or end_stats["higher_other_count"] > 0):
        raise SystemExit(
            f"[exp0] initialized ChatML token failed rank-1 check: start={start_stats}, end={end_stats}"
        )

    return {
        "shard": shard_path.name,
        "seed": int(seed),
        "target_norm": round(ref_norm, 5),
        "cos_im_start_im_end": round(cos_pair, 6),
        "im_start": start_stats,
        "im_end": end_stats,
    }


def export_base_nothink(
    base_model: str,
    output_dir: Path,
    force: bool = False,
    init_chatml_embeddings: bool = False,
    init_seed: int = 42,
) -> dict[str, object]:
    import json

    done_path = output_dir / DONE_MARKER
    if done_path.exists() and not force:
        try:
            existing = json.loads(done_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        if bool(existing.get("init_chatml_embeddings", False)) == bool(init_chatml_embeddings):
            print(f"[Skip] {output_dir} already exported (marker present)")
            return {"skipped": True, "output_dir": str(output_dir)}
        print(
            f"[Warn] {output_dir} marker has init_chatml_embeddings={existing.get('init_chatml_embeddings', False)} "
            f"!= requested {init_chatml_embeddings}; rebuilding.",
            flush=True,
        )

    from transformers import AutoTokenizer

    from src.training.trl_utils import configure_chatml_tokenizer

    snapshot = _resolve_snapshot(base_model)
    print(f"[exp0] base snapshot: {snapshot}")
    output_dir.mkdir(parents=True, exist_ok=True)
    # A partial export must never look complete: drop the marker first and write it last.
    done_path.unlink(missing_ok=True)

    linked: dict[str, str] = {}
    for path in sorted(snapshot.iterdir()):
        if not path.is_file():
            continue
        if path.name in TOKENIZER_FILES:
            continue  # rewritten below with the no-think template
        if path.suffix in WEIGHT_SUFFIXES or path.name in {"config.json", "model.safetensors.index.json"}:
            linked[path.name] = _link_or_copy(path, output_dir / path.name)

    tokenizer = configure_chatml_tokenizer(AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=False))
    tokenizer.save_pretrained(str(output_dir))

    # Align generation_config.json with merge_lora.py so vLLM/evalplus stop at <|im_end|> (151645).
    gen_cfg_path = snapshot / "generation_config.json"
    gen_cfg: dict[str, object] = {}
    if gen_cfg_path.exists():
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
    eos_ids: list[int] = []
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)
    if eos_ids:
        gen_cfg["eos_token_id"] = eos_ids
    if tokenizer.pad_token_id is not None:
        gen_cfg["pad_token_id"] = int(tokenizer.pad_token_id)
    (output_dir / "generation_config.json").write_text(
        json.dumps(gen_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    weights = [p for p in output_dir.iterdir() if p.suffix in WEIGHT_SUFFIXES]
    if not weights:
        raise SystemExit(f"[exp0] no weight shards found in {output_dir}; refusing to write a .done marker")
    if not (output_dir / "config.json").exists():
        raise SystemExit(f"[exp0] config.json missing in {output_dir}")

    chatml_init_stats: dict[str, Any] | None = None
    if init_chatml_embeddings:
        chatml_init_stats = init_chatml_special_token_embeddings(output_dir, tokenizer=tokenizer, seed=init_seed)
        linked[str(chatml_init_stats["shard"])] = "copy_modified"
        print(
            f"[exp0] initialized <|im_start|>/<|im_end|> embeddings in {chatml_init_stats['shard']}: "
            f"im_end={chatml_init_stats['im_end']}, cos={chatml_init_stats['cos_im_start_im_end']}",
            flush=True,
        )

    manifest = {
        "base_model": base_model,
        "snapshot": str(snapshot),
        "output_dir": str(output_dir),
        "weight_shards": [p.name for p in weights],
        "linked": linked,
        "chat_template": "no-think ChatML (QWEN_NO_THINK_CHAT_TEMPLATE)",
        "eos_token": tokenizer.eos_token,
        "eos_token_ids": eos_ids,
        "pad_token": tokenizer.pad_token,
        "init_chatml_embeddings": bool(init_chatml_embeddings),
        "chatml_embedding_init": chatml_init_stats,
    }

    done_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[exp0] exported {len(weights)} weight shard(s) to {output_dir} "
        f"(eos={tokenizer.eos_token}, pad={tokenizer.pad_token})"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the base model with the no-think ChatML tokenizer for the Exp 0 anchor")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/exp0_base_nothink"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--init-chatml-embeddings",
        action="store_true",
        help="Initialize <|im_start|> and <|im_end|> rows in embed_tokens to orthogonal normal-norm vectors.",
    )
    parser.add_argument("--init-seed", type=int, default=42)
    args = parser.parse_args()
    export_base_nothink(
        args.base_model,
        args.output_dir,
        force=args.force,
        init_chatml_embeddings=args.init_chatml_embeddings,
        init_seed=args.init_seed,
    )


if __name__ == "__main__":
    main()