from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.training.trl_utils import configure_chatml_tokenizer

DONE_MARKER = ".done"


def _remove_if_exists(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink(missing_ok=True)


def _drop_adapter_checkpoints(adapter_dir: Path) -> int:
    """Delete trainer checkpoints left inside the adapter directory after a successful merge.

    Each ``checkpoint-*`` holds a full copy of the LoRA weights plus optimizer state; with
    ``save_total_limit=2`` and seven SFT arms they are pure disk pressure once the merged model
    exists. Only called after the merge is verified complete.
    """
    removed = 0
    for ckpt in sorted(adapter_dir.glob("checkpoint-*")):
        if ckpt.is_dir():
            shutil.rmtree(ckpt, ignore_errors=True)
            removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA adapter into base bf16 weights with non-thinking ChatML tokenizer")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep checkpoint-* inside the adapter dir (default: delete them after a verified merge)",
    )
    args = parser.parse_args()

    done_marker = args.output_dir / DONE_MARKER
    if done_marker.exists() and not args.overwrite:
        print(f"[Skip] Merged model already complete: {args.output_dir}", flush=True)
        return
    if args.output_dir.exists() and not done_marker.exists():
        # A directory with config.json but no marker is the signature of an interrupted
        # save_pretrained (config is written before the weight shards). Merging over it is the
        # only safe choice: skipping would leave a truncated model that loads far downstream.
        print(
            f"[Warn] {args.output_dir} exists without {DONE_MARKER}; treating as an incomplete merge "
            "and rebuilding it.",
            flush=True,
        )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = configure_chatml_tokenizer(AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False))
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged = peft_model.merge_and_unload()

    eos_ids: list[int] = []
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)
    if eos_ids and getattr(merged, "generation_config", None) is not None:
        merged.generation_config.eos_token_id = eos_ids
        if tokenizer.pad_token_id is not None:
            merged.generation_config.pad_token_id = int(tokenizer.pad_token_id)

    # Invalidate any previous marker before touching the directory, so an interrupted rebuild can
    # never be mistaken for a finished one.
    _remove_if_exists(done_marker)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.output_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(args.output_dir))

    shards = sorted(p.name for p in args.output_dir.glob("*.safetensors"))
    total_bytes = sum(p.stat().st_size for p in args.output_dir.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"[Merge] No safetensors shards written to {args.output_dir}; merge failed.")

    done_marker.write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "adapter_dir": args.adapter_dir,
                "shards": shards,
                "total_bytes": total_bytes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    removed = 0 if args.keep_checkpoints else _drop_adapter_checkpoints(Path(args.adapter_dir))
    print(
        f"[Merge] Exported merged bf16 model ({len(shards)} shards, {total_bytes / 2**30:.1f} GiB) "
        f"+ no-think ChatML tokenizer to {args.output_dir}"
        + (f"; removed {removed} adapter checkpoint(s)" if removed else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()