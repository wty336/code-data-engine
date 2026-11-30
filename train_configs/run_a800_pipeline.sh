#!/usr/bin/env bash
set -euo pipefail

# Single A800 (80GB) bf16 closed-loop training & evaluation orchestration script.
# Prerequisite: run `python scripts/run_format.py` locally or here so data/formatted/ passes blocking sanity check.

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

merge_lora() {
  local base_model="$1"
  local adapter_dir="$2"
  local export_dir="$3"
  if [ -d "${export_dir}" ]; then
    echo "[Skip] Merged model exists: ${export_dir}"
    return
  fi
  llamafactory-cli export \
    --model_name_or_path "${base_model}" \
    --adapter_name_or_path "${adapter_dir}" \
    --template qwen \
    --finetuning_type lora \
    --export_dir "${export_dir}" \
    --export_size 4 \
    --export_legacy_format false
}

eval_model_full() {
  local tag="$1"
  local model_dir="$2"
  local is_base="${3:-false}"
  local out_dir="outputs/eval/${tag}"
  mkdir -p "${out_dir}"

  local ep_extra=""
  local lm_extra=""
  if [ "${is_base}" = "true" ]; then
    # Qwen3-4B-Base ships a chat_template; force raw base completion for Exp 0 anchor
    ep_extra="--force-base-prompt"
  else
    lm_extra="--apply_chat_template"
  fi

  evalplus.evaluate --model "${model_dir}" --dataset humaneval --backend vllm --greedy ${ep_extra} --root "${out_dir}"
  evalplus.evaluate --model "${model_dir}" --dataset mbpp --backend vllm --greedy ${ep_extra} --root "${out_dir}"
  python scripts/run_eval_lcb.py --model-path "${model_dir}" --output-jsonl "${out_dir}/lcb_holdout.jsonl"
  lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
    --tasks gsm8k --limit 200 --seed 42 ${lm_extra} --output_path "${out_dir}/gsm8k"
  lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
    --tasks mmlu --limit 400 --seed 42 ${lm_extra} --output_path "${out_dir}/mmlu"
}

echo "=== [1/5] Exp 0 Base Reference Anchor ==="
eval_model_full "exp0_base" "Qwen/Qwen3-4B-Base" "true"

echo "=== [2/5] SFT Arms (Exp 1 + Core 2-Seed Exp 1' / Exp 2a / Exp 2b) ==="
llamafactory-cli train train_configs/a800_sft_exp1_dirty8k.yaml
merge_lora "Qwen/Qwen3-4B-Base" "checkpoints/exp1_dirty_8k_s42" "checkpoints/exp1_dirty_8k_s42_merged"
eval_model_full "exp1_dirty_8k_s42" "checkpoints/exp1_dirty_8k_s42_merged"

for seed in 42 123; do
  for spec in "exp1_prime_dirty2k:exp1_prime_dirty_2k" "exp2a_clean2k:exp2a_clean_2k" "exp2b_mix2k:exp2b_mix_2k"; do
    cfg_key="${spec%%:*}"
    arm_id="${spec##*:}"
    cfg="train_configs/a800_sft_${cfg_key}.yaml"
    ckpt="checkpoints/${arm_id}_s${seed}"
    merged="${ckpt}_merged"
    llamafactory-cli train "${cfg}" seed="${seed}" output_dir="${ckpt}"
    merge_lora "Qwen/Qwen3-4B-Base" "${ckpt}" "${merged}"
    eval_model_full "${arm_id}_s${seed}" "${merged}"
  done
done

echo "=== [3/5] On-policy K=8 Sampling & Pass@8 Bucketing on unseen verifiable_rl_pool ==="
python scripts/run_onpolicy.py --model-path "checkpoints/exp2b_mix_2k_s42_merged"

echo "=== [4/5] Exp 3a On-policy DPO ==="
llamafactory-cli train train_configs/a800_dpo_exp3a_onpolicy.yaml model_name_or_path="checkpoints/exp2b_mix_2k_s42_merged"
merge_lora "checkpoints/exp2b_mix_2k_s42_merged" "checkpoints/exp3a_onpolicy_dpo_s42" "checkpoints/exp3a_onpolicy_dpo_s42_merged"
eval_model_full "exp3a_onpolicy_dpo_s42" "checkpoints/exp3a_onpolicy_dpo_s42_merged"

echo "=== [5/5] Exp 3b GRPO Ablation (Pass@8 Filtered vs Equal-Step Random) ==="
python scripts/run_grpo.py --config train_configs/a800_grpo_exp3b_filtered.yaml
merge_lora "checkpoints/exp2b_mix_2k_s42_merged" "checkpoints/exp3b_grpo_filtered_s42" "checkpoints/exp3b_grpo_filtered_s42_merged"
eval_model_full "exp3b_grpo_filtered_s42" "checkpoints/exp3b_grpo_filtered_s42_merged"

python scripts/run_grpo.py --config train_configs/a800_grpo_exp3b_random.yaml
merge_lora "checkpoints/exp2b_mix_2k_s42_merged" "checkpoints/exp3b_grpo_random_s42" "checkpoints/exp3b_grpo_random_s42_merged"
eval_model_full "exp3b_grpo_random_s42" "checkpoints/exp3b_grpo_random_s42_merged"

echo "All A800 Stage 3 runs finished! Generating reports/stage3_eval_report.md ..."
python scripts/run_report.py --eval-dir outputs/eval --report-path reports/stage3_eval_report.md
