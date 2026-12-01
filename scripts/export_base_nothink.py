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


def export_base_nothink(base_model: str, output_dir: Path, force: bool = False) -> dict[str, object]:
    if (output_dir / DONE_MARKER).exists() and not force:
        print(f"[Skip] {output_dir} already exported (marker present)")
        return {"skipped": True, "output_dir": str(output_dir)}

    from transformers import AutoTokenizer

    from src.training.trl_utils import configure_chatml_tokenizer

    snapshot = _resolve_snapshot(base_model)
    print(f"[exp0] base snapshot: {snapshot}")
    output_dir.mkdir(parents=True, exist_ok=True)
    # A partial export must never look complete: drop the marker first and write it last.
    (output_dir / DONE_MARKER).unlink(missing_ok=True)

    linked: dict[str, str] = {}
    for path in sorted(snapshot.iterdir()):
        if not path.is_file():
            continue
        if path.name in TOKENIZER_FILES:
            continue  # rewritten below with the no-think template
        if path.suffix in WEIGHT_SUFFIXES or path.name in {"config.json", "model.safetensors.index.json"}:
            linked[path.name] = _link_or_copy(path, output_dir / path.name)

    import json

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
    }

    (output_dir / DONE_MARKER).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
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
    args = parser.parse_args()
    export_base_nothink(args.base_model, args.output_dir, force=args.force)


if __name__ == "__main__":
    main()