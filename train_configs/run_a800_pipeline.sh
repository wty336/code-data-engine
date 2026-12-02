#!/usr/bin/env bash
# Single A800 (80GB) bf16 closed-loop training & evaluation orchestration (TRL + PEFT + vLLM).
#
# Every step is idempotent and individually re-runnable:
#   STAGE=all      full pipeline (default)
#   STAGE=sft      start at the SFT arms, continue to the end
#   STAGE=dpo      start at on-policy DPO, continue to the end
#   STAGE=report   only rebuild the report
#   SMOKE=1        ~10 min plumbing test: preflight -> 2 SFT steps -> merge -> 2 LCB problems
#   RESUME=1       resume each training run from its latest checkpoint-*
#   FORCE=1        re-run stages whose .done marker already exists
#   SKIP_PREFLIGHT=1  bypass the pre-flight gate (only if you just ran it yourself)
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

STAGE="${STAGE:-all}"
SMOKE="${SMOKE:-0}"
RESUME="${RESUME:-0}"
FORCE="${FORCE:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
FEWSHOT_MULTITURN="${FEWSHOT_MULTITURN:-auto}"  # auto | 1 | 0
MIN_FREE_GB="${MIN_FREE_GB:-120}"
MIN_FREE_GB_SMOKE="${MIN_FREE_GB_SMOKE:-15}"
EVALPLUS_TIMEOUT="${EVALPLUS_TIMEOUT:-1800}"  # seconds per evalplus run; a hang must not kill the queue
EVAL_TIMEOUT="${EVAL_TIMEOUT:-2700}"  # seconds per LCB / lm_eval run, same reasoning

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Base}"
MERGED_BASE="checkpoints/exp2b_mix_2k_s42_merged"
BASE_NOTHINK="checkpoints/exp0_base_chatml_init"

cfg_value() {
  python - "$1" <<'PYCFG'
import sys, yaml
node = yaml.safe_load(open("configs/experiments.yaml", encoding="utf-8"))
for key in sys.argv[1].split("."):
    node = node[key]
print(node)
PYCFG
}

GSM8K_LIMIT="${GSM8K_LIMIT:-$(cfg_value evaluation.lm_eval.gsm8k_limit)}"
MMLU_LIMIT="${MMLU_LIMIT:-$(cfg_value evaluation.lm_eval.mmlu_limit)}"

STAGE_ORDER=(preflight format sft onpolicy dpo grpo report)

stage_index() {
  local i=0 s
  for s in "${STAGE_ORDER[@]}"; do
    if [ "$s" = "$1" ]; then echo "$i"; return 0; fi
    i=$((i + 1))
  done
  echo "-1"
}

should_run() {
  if [ "${STAGE}" = "all" ]; then return 0; fi
  local start current
  start="$(stage_index "${STAGE}")"
  current="$(stage_index "$1")"
  if [ "${start}" -lt 0 ]; then
    echo "Unknown STAGE='${STAGE}'; choose one of ${STAGE_ORDER[*]}" >&2
    exit 2
  fi
  [ "${current}" -ge "${start}" ]
}

step_banner() { echo; echo "=== $* ==="; }

run_preflight() {
  local extra=("$@")
  if [ "${SKIP_PREFLIGHT}" = "1" ]; then
    echo "[Skip] SKIP_PREFLIGHT=1"
    return 0
  fi
  python scripts/preflight.py --min-free-gb "${MIN_FREE_GB}" "${extra[@]}"
}

merge_lora() {
  local base_model="$1" adapter_dir="$2" export_dir="$3" eval_tag="${4:-}"
  if [ -n "${eval_tag}" ] && [ -f "outputs/eval/${eval_tag}/.done" ] && [ "${FORCE}" != "1" ] && [ "${export_dir}" != "${MERGED_BASE}" ]; then
    echo "[Skip] merge ${export_dir} (eval ${eval_tag} already done)"
    return 0
  fi
  python scripts/merge_lora.py \
    --base-model "${base_model}" \
    --adapter-dir "${adapter_dir}" \
    --output-dir "${export_dir}"
}

run_sft() {
  local cfg="$1" seed="${2:-}" out="$3"
  if [ -f "${out}/.done" ] && [ "${FORCE}" != "1" ]; then echo "[Skip] ${out} already trained"; return 0; fi
  local extra=(--config "${cfg}" --output-dir "${out}")
  [ -n "${seed}" ] && extra+=(--seed "${seed}")
  [ "${RESUME}" = "1" ] && extra+=(--resume)
  python scripts/run_sft.py "${extra[@]}"
}

run_dpo() {
  local cfg="$1" model="$2" out="$3"
  if [ -f "${out}/.done" ] && [ "${FORCE}" != "1" ]; then echo "[Skip] ${out} already trained"; return 0; fi
  local extra=(--config "${cfg}" --model-path "${model}" --output-dir "${out}")
  [ "${RESUME}" = "1" ] && extra+=(--resume)
  python scripts/run_dpo.py "${extra[@]}"
}

run_grpo() {
  local cfg="$1" out="$2"
  if [ -f "${out}/.done" ] && [ "${FORCE}" != "1" ]; then echo "[Skip] ${out} already trained"; return 0; fi
  local extra=(--config "${cfg}")
  [ "${RESUME}" = "1" ] && extra+=(--resume)
  python scripts/run_grpo.py "${extra[@]}"
}

resolve_lm_eval_fewshot_flag() {
  # Probe --fewshot_as_multiturn once (on first eval, or obey explicit 0/1) and lock the result under
  # outputs/eval/.lm_eval_fewshot_multiturn so all 11 arms use identical lm_eval flags.
  local model_dir="$1"
  local cache_file="outputs/eval/.lm_eval_fewshot_multiturn"
  mkdir -p "outputs/eval"

  if [ "${FEWSHOT_MULTITURN}" = "1" ]; then
    printf "1\n" > "${cache_file}"
  elif [ "${FEWSHOT_MULTITURN}" = "0" ]; then
    printf "0\n" > "${cache_file}"
  elif [ ! -f "${cache_file}" ]; then
    local supported="0"
    if lm_eval --help 2>&1 | grep -q -- "--fewshot_as_multiturn"; then
      local probe_dir="/tmp/lm_eval_multiturn_probe"
      rm -rf "${probe_dir}"
      if lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
          --tasks gsm8k --limit 2 --seed 42 --apply_chat_template --fewshot_as_multiturn \
          --output_path "${probe_dir}/gsm8k" && \
         lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
          --tasks mmlu --limit 2 --seed 42 --apply_chat_template --fewshot_as_multiturn \
          --output_path "${probe_dir}/mmlu"; then
        supported="1"
      fi
      rm -rf "${probe_dir}"
    fi
    printf "%s\n" "${supported}" > "${cache_file}"
  fi

  local enabled
  enabled="$(tr -d '[:space:]' < "${cache_file}")"
  if [ "${enabled}" = "1" ]; then
    echo "[lm_eval] locked protocol: --apply_chat_template --fewshot_as_multiturn" >&2
    printf -- "--fewshot_as_multiturn\n"
  else
    echo "[lm_eval] locked protocol: --apply_chat_template (single-turn 5-shot fallback)" >&2
  fi
}

run_evalplus() {
  # vLLM 0.8.5 V1's engine-client teardown deadlocks: evalplus' `del model_runner` sends one more
  # ZMQ request after the engine process already exited, so the parent blocks forever (observed on
  # MBPP: 53 min idle, 22 s total CPU, py-spy stack parked in zmq send from codegen.py:227). The V0
  # engine does not use that ZMQ client. The timeout is a second line of defence: one stuck dataset
  # must cost that dataset's score, never the whole multi-hour queue.
  local model_dir="$1" dataset="$2" out_dir="$3"
  if ! VLLM_USE_V1=0 timeout "${EVALPLUS_TIMEOUT}" evalplus.evaluate \
      --model "${model_dir}" --dataset "${dataset}" --backend vllm --greedy --root "${out_dir}"; then
    echo "[WARN] evalplus ${dataset} failed or timed out for ${model_dir}; continuing without it" >&2
  fi
}

eval_model_full() {
  # One protocol for every arm, including the Exp 0 anchor: same no-think ChatML tokenizer, same
  # commands, same limits. Only the weights differ.
  local tag="$1" model_dir="$2"
  local out_dir="outputs/eval/${tag}"
  if [ -f "${out_dir}/.done" ] && [ "${FORCE}" != "1" ]; then echo "[Skip] eval ${tag} already done"; return 0; fi
  step_banner "eval ${tag}"
  mkdir -p "${out_dir}"

  local lm_eval_extra=()
  local multiturn_flag
  multiturn_flag="$(resolve_lm_eval_fewshot_flag "${model_dir}")"
  if [ -n "${multiturn_flag}" ]; then
    lm_eval_extra+=("${multiturn_flag}")
  fi

  run_evalplus "${model_dir}" humaneval "${out_dir}"
  run_evalplus "${model_dir}" mbpp "${out_dir}"
  if ! timeout "${EVAL_TIMEOUT}" python scripts/run_eval_lcb.py --model-path "${model_dir}" --output-jsonl "${out_dir}/lcb_holdout.jsonl"; then
    echo "[WARN] lcb failed or timed out for ${model_dir}; continuing without it" >&2
  fi
  lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
    --tasks gsm8k --limit "${GSM8K_LIMIT}" --seed 42 --apply_chat_template "${lm_eval_extra[@]+"${lm_eval_extra[@]}"}" --output_path "${out_dir}/gsm8k"
  # MMLU is scored by loglikelihood over the answer letter. Wrapping that document in ChatML
  # collapses the letter scores for the base anchor to chance (0.2556 vs 0.7544 measured), which
  # would make every SFT arm look +25pp smarter on "anti-forgetting". This task therefore keeps
  # the canonical plain 5-shot protocol for all arms. GSM8K stays chat-formatted: it is a
  # generation task and the anchor already scores 0.835 there, so no format penalty is masked.
  lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
    --tasks mmlu --limit "${MMLU_LIMIT}" --seed 42 --output_path "${out_dir}/mmlu"
  touch "${out_dir}/.done"
  # ~8 GiB per merged bf16 arm. Drop it once eval is done so 10 arms never need 80 GiB at once.
  # Only *_merged dirs are eligible (LoRA adapters and the exp0 anchor symlinks must survive), and
  # MERGED_BASE is kept because [4/6]-[6/6] still merge on top of it.
  case "${model_dir}" in
    *_merged)
      if [ "${KEEP_MERGED:-0}" != "1" ] && [ "${model_dir}" != "${MERGED_BASE}" ]; then
        rm -rf -- "${model_dir}"
        echo "[cleanup] freed ${model_dir}" >&2
      fi
      ;;
  esac
}

# ======================================================================================
# SMOKE: bounded plumbing test. Nothing here is a measurement.
# ======================================================================================
if [ "${SMOKE}" = "1" ]; then
  step_banner "SMOKE [0/4] pre-flight"
  MIN_FREE_GB="${MIN_FREE_GB_SMOKE}" run_preflight

  step_banner "SMOKE [1/4] Export ChatML-init base + SFT arm Exp 2b, 2 optimizer steps"
  python scripts/export_base_nothink.py --base-model "${BASE_MODEL}" --output-dir "${BASE_NOTHINK}" --init-chatml-embeddings
  python scripts/run_sft.py --config train_configs/a800_sft_exp2b_mix2k.yaml \
    --seed 42 --output-dir checkpoints/smoke_exp2b --max-steps 2
  test -f checkpoints/smoke_exp2b/.done || { echo "SMOKE FAILED: SFT produced no .done marker" >&2; exit 1; }

  step_banner "SMOKE [2/4] merge LoRA into bf16"
  python scripts/merge_lora.py --base-model "${BASE_NOTHINK}" \
    --adapter-dir checkpoints/smoke_exp2b \
    --output-dir checkpoints/smoke_exp2b_merged
  test -f checkpoints/smoke_exp2b_merged/.done || { echo "SMOKE FAILED: merge produced no .done marker" >&2; exit 1; }

  step_banner "SMOKE [3/4] 2-problem LiveCodeBench eval (vLLM + sandbox path)"
  python scripts/run_eval_lcb.py --model-path checkpoints/smoke_exp2b_merged \
    --output-jsonl outputs/eval/smoke_exp2b/lcb_holdout.jsonl --limit 2

  step_banner "SMOKE [4/4] GRPO config/geometry contract (no training)"
  python scripts/preflight.py --only trl

  echo
  echo "SMOKE PASSED: SFT -> merge -> vLLM eval -> TRL GRPO contract all exercised."
  echo "Now run STAGE=all without SMOKE to start the real campaign."
  exit 0
fi

# ======================================================================================
# FULL PIPELINE
# ======================================================================================
step_banner "[0/6] Pre-flight gate"
preflight_args=()
case "${STAGE}" in
  dpo | grpo | report) preflight_args+=(--require-stage3) ;;
esac
run_preflight "${preflight_args[@]+"${preflight_args[@]}"}"

if [ "${STAGE}" = "format" ]; then
  step_banner "[1/6] Regenerate formatted arms (scripts/run_format.py)"
  python scripts/run_format.py
fi

if should_run sft; then
  step_banner "[2/6] Exp 0 base reference anchor (no-think ChatML + orthogonal special token init)"
  python scripts/export_base_nothink.py --base-model "${BASE_MODEL}" --output-dir "${BASE_NOTHINK}" --init-chatml-embeddings
  eval_model_full "exp0_base" "${BASE_NOTHINK}"

  step_banner "[3/6] SFT arms (Exp 1 + two-seed Exp 1' / Exp 2a / Exp 2b)"
  run_sft train_configs/a800_sft_exp1_dirty8k.yaml "" "checkpoints/exp1_dirty_8k_s42"
  merge_lora "${BASE_NOTHINK}" "checkpoints/exp1_dirty_8k_s42" "checkpoints/exp1_dirty_8k_s42_merged" "exp1_dirty_8k_s42"
  eval_model_full "exp1_dirty_8k_s42" "checkpoints/exp1_dirty_8k_s42_merged"

  for seed in 42 123; do
    for spec in "exp1_prime_dirty2k:exp1_prime_dirty_2k" "exp2a_clean2k:exp2a_clean_2k" "exp2b_mix2k:exp2b_mix_2k"; do
      cfg_key="${spec%%:*}"
      arm_id="${spec##*:}"
      cfg="train_configs/a800_sft_${cfg_key}.yaml"
      ckpt="checkpoints/${arm_id}_s${seed}"
      merged="${ckpt}_merged"
      run_sft "${cfg}" "${seed}" "${ckpt}"
      merge_lora "${BASE_NOTHINK}" "${ckpt}" "${merged}" "${arm_id}_s${seed}"
      eval_model_full "${arm_id}_s${seed}" "${merged}"
    done
  done
fi

if should_run onpolicy; then
  step_banner "[4/6] On-policy K=8 sampling & pass@8 bucketing on unseen verifiable_rl_pool"
  python scripts/run_onpolicy.py --model-path "${MERGED_BASE}"
fi

if should_run dpo; then
  step_banner "[5/6] Exp 3a on-policy DPO"
  run_dpo train_configs/a800_dpo_exp3a_onpolicy.yaml "${MERGED_BASE}" "checkpoints/exp3a_onpolicy_dpo_s42"
  merge_lora "${MERGED_BASE}" "checkpoints/exp3a_onpolicy_dpo_s42" "checkpoints/exp3a_onpolicy_dpo_s42_merged" "exp3a_onpolicy_dpo_s42"
  eval_model_full "exp3a_onpolicy_dpo_s42" "checkpoints/exp3a_onpolicy_dpo_s42_merged"
fi

if should_run grpo; then
  step_banner "[6/6] Exp 3b GRPO ablation (pass@8 filtered vs equal-step random)"
  run_grpo train_configs/a800_grpo_exp3b_filtered.yaml "checkpoints/exp3b_grpo_filtered_s42"
  merge_lora "${MERGED_BASE}" "checkpoints/exp3b_grpo_filtered_s42" "checkpoints/exp3b_grpo_filtered_s42_merged" "exp3b_grpo_filtered_s42"
  eval_model_full "exp3b_grpo_filtered_s42" "checkpoints/exp3b_grpo_filtered_s42_merged"

  run_grpo train_configs/a800_grpo_exp3b_random.yaml "checkpoints/exp3b_grpo_random_s42"
  merge_lora "${MERGED_BASE}" "checkpoints/exp3b_grpo_random_s42" "checkpoints/exp3b_grpo_random_s42_merged" "exp3b_grpo_random_s42"
  eval_model_full "exp3b_grpo_random_s42" "checkpoints/exp3b_grpo_random_s42_merged"
fi

if should_run report; then
  step_banner "Report"
  python scripts/run_report.py --eval-dir outputs/eval --report-path reports/stage3_eval_report.md
fi

echo
echo "All Stage 3 runs finished; report at reports/stage3_eval_report.md"