from __future__ import annotations

import argparse
from pathlib import Path

from src.training.trl_utils import configure_chatml_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA adapter into base bf16 weights with non-thinking ChatML tokenizer")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists() and (args.output_dir / "config.json").exists() and not args.overwrite:
        print(f"[Skip] Merged model already exists: {args.output_dir}", flush=True)
        return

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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.output_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"[Merge] Exported merged bf16 model + no-think ChatML tokenizer to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
