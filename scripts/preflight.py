"""Pre-flight gate for the Stage 3 A800 run.

Every failure mode this script checks has the same shape: it costs nothing to detect now and
tens of minutes to hours to discover later. The pipeline's first action is a 30-60 minute Exp 0
evaluation, so a missing JSONL or an unsupported evalplus flag must be caught before that, not
after.

Checks
    1. env      python / torch / CUDA / driver visibility
    2. pkgs     installed versions of the training + eval stack against the known-good floor
    3. trl      real TRL signatures fed through the repo's own compatibility layer, without training
    4. data     every JSONL the pipeline reads exists and has the expected number of rows
    5. disk     free space for ~10 merged 4B models plus the base cache
    6. cli      evalplus / lm_eval flags the pipeline actually passes
    7. gpu      accelerator present with enough memory for bf16 LoRA + vLLM

Usage
    python scripts/preflight.py                     # full gate, exit 1 on any FAIL
    python scripts/preflight.py --only data,disk    # subset
    python scripts/preflight.py --json out.json     # machine-readable copy
    python scripts/preflight.py --allow-no-gpu      # CPU-only box / CI
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""
    hint: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "", hint: str = "") -> None:
        self.checks.append(Check(name=name, status=status, detail=detail, hint=hint))

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.status == WARN]

    def render(self) -> str:
        width = max((len(c.name) for c in self.checks), default=10)
        lines = []
        for c in self.checks:
            lines.append(f"[{c.status:4}] {c.name.ljust(width)}  {c.detail}")
            if c.hint and c.status in (FAIL, WARN):
                lines.append(f"       {' ' * width}  -> {c.hint}")
        lines.append("")
        lines.append(
            f"{len(self.checks)} checks: "
            f"{sum(1 for c in self.checks if c.status == PASS)} pass, "
            f"{len(self.warnings)} warn, {len(self.failures)} fail, "
            f"{sum(1 for c in self.checks if c.status == SKIP)} skip"
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 1. environment
# --------------------------------------------------------------------------------------
def check_env(report: Report, allow_no_gpu: bool) -> None:
    py_ok = sys.version_info >= (3, 10)
    report.add("python", PASS if py_ok else FAIL, sys.version.split()[0],
               "" if py_ok else "requires-python >= 3.10")

    if importlib.util.find_spec("torch") is None:
        report.add("torch", FAIL, "not installed", "pip install -r requirements-train.txt")
        report.add("cuda", SKIP if allow_no_gpu else FAIL, "torch missing")
        return

    import torch

    report.add("torch", PASS, f"{torch.__version__} (cuda build: {torch.version.cuda})")
    if not torch.cuda.is_available():
        report.add("cuda", SKIP if allow_no_gpu else FAIL, "torch.cuda.is_available() is False",
                   "the pipeline needs one visible A800; check driver/CUDA_VISIBLE_DEVICES")
        return
    report.add("cuda", PASS, f"{torch.cuda.device_count()} device(s), CUDA {torch.version.cuda}")


# --------------------------------------------------------------------------------------
# 2. packages
# --------------------------------------------------------------------------------------
# Floor versions: below these the compatibility layer cannot express the Stage 3 contracts.
MIN_VERSIONS: dict[str, str] = {
    "transformers": "4.51.0",
    "trl": "0.17.0",
    "peft": "0.14.0",
    "accelerate": "1.3.0",
    "datasets": "2.19.0",
    "torch": "2.5.0",
    "vllm": "0.8.5",
    "evalplus": "0.3.1",
    "lm_eval": "0.4.7",
}
DIST_NAMES = {"lm_eval": "lm-eval"}


def _version_tuple(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in text.replace("+", ".").split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_packages(report: Report) -> None:
    from importlib.metadata import PackageNotFoundError, version

    for module, floor in MIN_VERSIONS.items():
        dist = DIST_NAMES.get(module, module)
        try:
            installed = version(dist)
        except PackageNotFoundError:
            report.add(f"pkg:{dist}", FAIL, "not installed", f"need >= {floor}")
            continue
        ok = _version_tuple(installed) >= _version_tuple(floor)
        report.add(f"pkg:{dist}", PASS if ok else FAIL, f"{installed} (floor {floor})",
                   "" if ok else f"pip install '{dist}>={floor}' or use requirements-train.txt")


# --------------------------------------------------------------------------------------
# 3. TRL contracts, exercised through the repo's own builders
# --------------------------------------------------------------------------------------
def _dummy_sft_cfg() -> dict[str, Any]:
    return {"output_dir": "/tmp/preflight_sft", "max_steps": 70, "warmup_ratio": 0.05,
            "max_seq_len": 3072, "bf16": True}


def _dummy_grpo_cfg() -> dict[str, Any]:
    return {"output_dir": "/tmp/preflight_grpo", "max_steps": 120, "num_generations": 8,
            "per_device_train_batch_size": 8, "gradient_accumulation_steps": 4,
            "generation_batch_size": 32, "use_vllm": True, "beta": 0.04}


def check_trl_contract(report: Report) -> None:
    try:
        import trl
        from trl import GRPOConfig, SFTConfig, SFTTrainer
    except Exception as exc:  # noqa: BLE001
        report.add("trl:import", FAIL, f"{type(exc).__name__}: {exc}", "pip install -r requirements-train.txt")
        return
    report.add("trl:import", PASS, f"trl {trl.__version__}")

    from src.evaluation.grpo_reward import TRLCompatError as GrpoCompatError
    from src.evaluation.grpo_reward import (
        build_compatible_grpo_kwargs,
        plan_grpo_batches,
    )
    from src.training.trl_utils import (
        TRLCompatError,
        build_compatible_sft_kwargs,
        resolve_sft_skip_prepare,
    )

    sft_params = set(inspect.signature(SFTConfig.__init__).parameters)
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
    try:
        sft_kwargs = build_compatible_sft_kwargs(_dummy_sft_cfg(), sft_params, trainer_params)
        _, where = resolve_sft_skip_prepare(sft_kwargs, trainer_params)
    except TRLCompatError as exc:
        report.add("trl:sft_contract", FAIL, str(exc).splitlines()[0],
                   "pin trl>=0.17 / transformers>=4.51, or read the full message from the builder")
    else:
        report.add(
            "trl:sft_contract",
            PASS,
            f"skip_prepare_dataset via {where}; "
            f"warmup={'steps' if 'warmup_steps' in sft_kwargs else 'ratio'}; "
            f"len={sft_kwargs.get('max_length', sft_kwargs.get('max_seq_length'))}",
        )

    grpo_params = set(inspect.signature(GRPOConfig.__init__).parameters)
    try:
        plan = plan_grpo_batches(_dummy_grpo_cfg())
        grpo_kwargs = build_compatible_grpo_kwargs(_dummy_grpo_cfg(), grpo_params)
    except GrpoCompatError as exc:
        report.add("trl:grpo_contract", FAIL, str(exc).splitlines()[0],
                   "GRPO would silently degrade; fix the version or the batch geometry before running")
    else:
        completion = grpo_kwargs.get("max_completion_length", grpo_kwargs.get("max_new_tokens"))
        gen = grpo_kwargs.get("generation_batch_size", grpo_kwargs.get("steps_per_generation"))
        report.add(
            "trl:grpo_contract",
            PASS,
            f"prompts/step={plan['prompts_per_step']} completion_len={completion} gen={gen} "
            f"vllm={grpo_kwargs.get('use_vllm', False)}",
        )

    if "GRPOTrainer" not in dir(trl):
        report.add("trl:grpo_trainer", FAIL, "GRPOTrainer missing", "trl too old for Stage 3b")


# --------------------------------------------------------------------------------------
# 4. data
# --------------------------------------------------------------------------------------
@dataclass
class DataRequirement:
    path: str
    min_rows: int
    produced_by: str


REQUIRED_DATA: tuple[DataRequirement, ...] = (
    DataRequirement("data/formatted/exp1_dirty_8k.jsonl", 8000, "scripts/run_format.py (Stage 1-2)"),
    DataRequirement("data/formatted/exp1_prime_dirty_2k.jsonl", 2350, "scripts/run_format.py (Stage 1-2)"),
    DataRequirement("data/formatted/exp2a_clean_2k.jsonl", 2350, "scripts/run_format.py (Stage 1-2)"),
    DataRequirement("data/formatted/exp2b_mix_2k.jsonl", 2350, "scripts/run_format.py (Stage 1-2)"),
    DataRequirement("data/synthesized/verifiable_rl_pool.jsonl", 1000, "Stage 2 synthesis"),
)
# Produced on the GPU by [3/5]; only required when starting from a later stage.
STAGE3_DATA: tuple[DataRequirement, ...] = (
    DataRequirement("data/formatted/exp3a_onpolicy_dpo.jsonl", 50, "scripts/run_onpolicy.py"),
    DataRequirement("data/formatted/grpo_filtered_pool.jsonl", 8, "scripts/run_onpolicy.py"),
    DataRequirement("data/formatted/grpo_random_pool.jsonl", 8, "scripts/run_onpolicy.py"),
)


def _count_rows(path: Path) -> int:
    if not path.is_file():
        return -1
    rows = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            rows += chunk.count(b"\n")
    return rows


def check_data(report: Report, require_stage3: bool) -> None:
    requirements = REQUIRED_DATA + (STAGE3_DATA if require_stage3 else ())
    for req in requirements:
        path = PROJECT_ROOT / req.path
        if not path.exists():
            report.add(f"data:{Path(req.path).name}", FAIL, "missing",
                       f"produced by {req.produced_by}; upload it or run that stage first")
            continue
        rows = _count_rows(path)
        if rows < req.min_rows:
            report.add(f"data:{Path(req.path).name}", FAIL, f"{rows} rows < {req.min_rows}",
                       f"produced by {req.produced_by}")
        else:
            report.add(f"data:{Path(req.path).name}", PASS, f"{rows} rows")


# --------------------------------------------------------------------------------------
# 4b. training-config coherence (the numbers the report will quote)
# --------------------------------------------------------------------------------------
SFT_2K_ARMS = {
    "exp1_dirty_8k": (8000, "a800_sft_exp1_dirty8k.yaml"),
    "exp1_prime_dirty_2k": (2350, "a800_sft_exp1_prime_dirty2k.yaml"),
    "exp2a_clean_2k": (2350, "a800_sft_exp2a_clean2k.yaml"),
    "exp2b_mix_2k": (2350, "a800_sft_exp2b_mix2k.yaml"),
}


def check_config(report: Report) -> None:
    """Catch config drift before it becomes a report claim.

    Every number below is quoted in the final report, and `sft_arms.unified_max_steps` used to be a
    key nothing read — a silent edit there would leave the yamls (and the report) unchanged.
    """
    try:
        import yaml
    except ModuleNotFoundError:
        report.add("cfg:yaml", SKIP, "PyYAML not installed")
        return

    exp_path = PROJECT_ROOT / "configs" / "experiments.yaml"
    if not exp_path.exists():
        report.add("cfg:experiments", FAIL, "configs/experiments.yaml missing")
        return
    exp = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    sft_cfg = exp["sft_arms"]
    unified_steps = int(sft_cfg["unified_max_steps"])
    eff_bs = int(sft_cfg["effective_batch_size"])
    cutoff = int(sft_cfg["cutoff_len"])
    sanity_seq = int(exp["sanity_check"]["max_seq_len"])

    report.add(
        "cfg:seq_len",
        PASS if cutoff == sanity_seq else FAIL,
        f"sft_arms.cutoff_len={cutoff}, sanity_check.max_seq_len={sanity_seq}",
        "" if cutoff == sanity_seq else "the packed dataset and the sanity check must use the same cap",
    )

    for arm_id, (expected_rows, fname) in SFT_2K_ARMS.items():
        path = PROJECT_ROOT / "train_configs" / fname
        if not path.exists():
            report.add(f"cfg:{arm_id}", FAIL, f"{fname} missing")
            continue
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        problems: list[str] = []
        batch = int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"])
        if batch != eff_bs:
            problems.append(f"per_device*grad_accum={batch} != effective_batch_size={eff_bs}")
        if int(cfg["max_seq_len"]) != cutoff:
            problems.append(f"max_seq_len={cfg['max_seq_len']} != {cutoff}")
        if "max_steps" in cfg and int(cfg["max_steps"]) != unified_steps:
            problems.append(f"max_steps={cfg['max_steps']} != sft_arms.unified_max_steps={unified_steps}")
        if "max_steps" not in cfg and "num_train_epochs" not in cfg:
            problems.append("neither max_steps nor num_train_epochs is set")
        dataset = cfg.get("dataset_path")
        if not dataset:
            problems.append("dataset_path missing")
        elif not (PROJECT_ROOT / str(dataset)).exists():
            problems.append(f"dataset_path {dataset} does not exist")
        elif _count_rows(PROJECT_ROOT / str(dataset)) < expected_rows:
            problems.append(f"{dataset} has fewer than {expected_rows} rows")
        if problems:
            report.add(f"cfg:{arm_id}", FAIL, "; ".join(problems), "fix the yaml, not the report")
        else:
            schedule = f"max_steps={cfg['max_steps']}" if "max_steps" in cfg else f"epochs={cfg['num_train_epochs']}"
            report.add(f"cfg:{arm_id}", PASS, f"{schedule}, eff_bs={batch}, seq={cutoff}")

    grpo_files = sorted((PROJECT_ROOT / "train_configs").glob("a800_grpo_exp3b_*.yaml"))
    if not grpo_files:
        report.add("cfg:grpo", WARN, "no GRPO yaml found")
    for path in grpo_files:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        problems = []
        if int(cfg["num_generations"]) != int(exp["onpolicy"]["num_samples_k"]):
            problems.append(f"num_generations={cfg['num_generations']} != onpolicy.num_samples_k={exp['onpolicy']['num_samples_k']}")
        gen_bs = int(cfg.get("generation_batch_size", 0))
        if gen_bs and gen_bs // int(cfg["num_generations"]) < 2:
            problems.append(f"generation_batch_size={gen_bs} gives <2 prompts per step")
        if "max_steps" not in cfg:
            problems.append("max_steps missing (the equal-step ablation needs it)")
        report.add(
            f"cfg:{path.stem}",
            FAIL if problems else PASS,
            "; ".join(problems) if problems else f"max_steps={cfg['max_steps']}, {gen_bs // int(cfg['num_generations'])} prompts/step",
            "the two GRPO arms must keep identical pools and step counts" if problems else "",
        )


# --------------------------------------------------------------------------------------
# 5. disk
# --------------------------------------------------------------------------------------
def check_disk(report: Report, min_free_gb: float) -> None:
    usage = shutil.disk_usage(PROJECT_ROOT)
    free_gb = usage.free / 2**30
    detail = f"{free_gb:.0f} GiB free of {usage.total / 2**30:.0f} GiB"
    if free_gb < min_free_gb:
        report.add("disk", FAIL, detail,
                   f"need >= {min_free_gb:.0f} GiB: 10 merged 4B bf16 models (~82 GiB) + base cache (~8 GiB)")
    else:
        report.add("disk", PASS, detail)


# --------------------------------------------------------------------------------------
# 6. CLI flags
# --------------------------------------------------------------------------------------
EVALPLUS_CODEGEN_PARAMS = ("backend", "greedy", "root")
LM_EVAL_FLAGS = ("--apply_chat_template", "--limit", "--model_args", "--output_path")


def _help_text(argv: list[str]) -> tuple[str, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=180, check=False)
    except FileNotFoundError:
        return "", f"executable not found: {argv[0]}"
    except subprocess.TimeoutExpired:
        return "", f"timed out after 180s: {' '.join(argv)}"
    text = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode not in (0, 2):  # argparse --help exits 0; some CLIs exit 2
        return text, f"exit {proc.returncode}"
    return text, ""


def _check_evalplus_cli(report: Report) -> None:
    _, err = _help_text(["evalplus.evaluate", "--help"])
    if err:
        report.add("cli:evalplus.evaluate", FAIL, err, "install the gpu extras from requirements-train.txt")
        return
    try:
        from evalplus.codegen import run_codegen
    except Exception as exc:  # noqa: BLE001
        report.add("cli:evalplus.evaluate", FAIL, f"cannot import evalplus.codegen.run_codegen: {exc}")
        return
    # evalplus.evaluate uses python-fire with **model_kwargs forwarded to run_codegen, so --help
    # omits --backend/--greedy/--root even though evaluate accepts them.
    codegen_params = set(inspect.signature(run_codegen).parameters)
    missing = [f"--{p}" for p in EVALPLUS_CODEGEN_PARAMS if p not in codegen_params]
    if missing:
        report.add("cli:evalplus.evaluate", FAIL, f"run_codegen missing {missing}", "the pipeline passes these flags unconditionally")
    else:
        report.add("cli:evalplus.evaluate", PASS, "all flags present (via run_codegen **model_kwargs)")


def check_cli(report: Report) -> None:
    _check_evalplus_cli(report)
    text, err = _help_text(["lm_eval", "--help"])
    if err:
        report.add("cli:lm_eval", FAIL, err, "install the gpu extras from requirements-train.txt")
        return
    missing = [f for f in LM_EVAL_FLAGS if f not in text]
    if missing:
        report.add("cli:lm_eval", FAIL, f"missing {missing}", "the pipeline passes these flags unconditionally")
        return
    optional_missing = [f for f in ("--fewshot_as_multiturn",) if f not in text]
    if optional_missing:
        report.add("cli:lm_eval", WARN, f"ok, but absent: {optional_missing}",
                   "run_a800_pipeline.sh will probe --fewshot_as_multiturn and fall back to --apply_chat_template only")
    else:
        report.add("cli:lm_eval", PASS, "all flags present")


def check_vllm(report: Report) -> None:
    if importlib.util.find_spec("vllm") is None:
        report.add("vllm", FAIL, "not importable", "pip install 'vllm>=0.8.5' (Qwen3 support)")
        return
    try:
        import vllm

        report.add("vllm", PASS, vllm.__version__)
    except Exception as exc:  # noqa: BLE001
        report.add("vllm", FAIL, f"{type(exc).__name__}: {exc}", "vllm import fails; check torch/CUDA ABI")


# --------------------------------------------------------------------------------------
# 7. gpu
# --------------------------------------------------------------------------------------
def check_gpu(report: Report, min_gpu_gb: float, allow_no_gpu: bool) -> None:
    if importlib.util.find_spec("torch") is None:
        report.add("gpu", SKIP, "torch missing")
        return
    import torch

    if not torch.cuda.is_available():
        report.add("gpu", SKIP if allow_no_gpu else FAIL, "no CUDA device")
        return
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 2**30
    name = props.name
    if total_gb < min_gpu_gb:
        report.add("gpu", WARN, f"{name} {total_gb:.0f} GiB < {min_gpu_gb:.0f} GiB",
                   "merged 4B bf16 export + vLLM may not fit; lower vllm_gpu_memory_utilization")
    else:
        report.add("gpu", PASS, f"{name} {total_gb:.0f} GiB")


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
GROUPS = {
    "env": lambda r, a: check_env(r, a.allow_no_gpu),
    "pkg": lambda r, a: check_packages(r),
    "trl": lambda r, a: check_trl_contract(r),
    "cfg": lambda r, a: check_config(r),
    "data": lambda r, a: check_data(r, a.require_stage3),
    "disk": lambda r, a: check_disk(r, a.min_free_gb),
    "cli": lambda r, a: check_cli(r),
    "vllm": lambda r, a: check_vllm(r),
    "gpu": lambda r, a: check_gpu(r, a.min_gpu_gb, a.allow_no_gpu),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-flight gate for the Stage 3 A800 run")
    parser.add_argument("--only", type=str, default="", help=f"comma-separated subset of {sorted(GROUPS)}")
    parser.add_argument("--min-free-gb", type=float, default=120.0)
    parser.add_argument("--min-gpu-gb", type=float, default=70.0)
    parser.add_argument("--allow-no-gpu", action="store_true", help="downgrade missing CUDA to SKIP (CI / laptop)")
    parser.add_argument("--require-stage3", action="store_true",
                        help="also require the on-policy DPO / GRPO pools produced by [3/5]")
    parser.add_argument("--json", type=Path, default=None, help="write the report as JSON")
    args = parser.parse_args()

    # The builders are imported from src/, which is not installed when running from a checkout.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    selected = [g.strip() for g in args.only.split(",") if g.strip()] or list(GROUPS)
    unknown = [g for g in selected if g not in GROUPS]
    if unknown:
        print(f"Unknown group(s) {unknown}; choose from {sorted(GROUPS)}", file=sys.stderr)
        return 2

    report = Report()
    for group in selected:
        try:
            GROUPS[group](report, args)
        except Exception as exc:  # noqa: BLE001 - a crashing check is itself a finding
            report.add(f"{group}:crashed", FAIL, f"{type(exc).__name__}: {exc}",
                       "fix the exception; the check could not complete")

    print(report.render(), flush=True)
    if args.json:
        args.json.write_text(
            json.dumps({"checks": [asdict(c) for c in report.checks]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nJSON report written to {args.json}")

    if report.failures:
        print("\nPREFLIGHT FAILED - do not start the pipeline. Fix the FAIL rows above.", file=sys.stderr)
        return 1
    if report.warnings:
        print("\nPREFLIGHT PASSED with warnings - read the WARN rows before a 12h run.")
    else:
        print("\nPREFLIGHT PASSED - safe to start train_configs/run_a800_pipeline.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())