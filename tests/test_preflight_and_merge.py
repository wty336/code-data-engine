"""Tests for the pre-flight gate and the merge bookkeeping it protects.

These cover the pure/IO parts only: the package, CLI and GPU probes need the real A800 stack and
are exercised by `python scripts/preflight.py` on the server.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scripts import preflight
from scripts.merge_lora import DONE_MARKER, _drop_adapter_checkpoints
from scripts.preflight import (
    FAIL,
    PASS,
    Report,
    _count_rows,
    _version_tuple,
    check_data,
    check_disk,
)


def test_version_tuple_handles_local_and_cuda_suffixes() -> None:
    assert _version_tuple("2.6.0") == (2, 6, 0)
    assert _version_tuple("2.6.0+cu121") == (2, 6, 0, 121)
    assert _version_tuple("0.17.0.dev0") == (0, 17, 0, 0)
    assert _version_tuple("4.51.3") > _version_tuple("4.51.0")
    assert _version_tuple("0.8.5") < _version_tuple("0.9.0")


def test_count_rows_counts_trailing_newline_files(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": 3}\n', encoding="utf-8")
    assert _count_rows(path) == 3
    assert _count_rows(tmp_path / "missing.jsonl") == -1


def test_check_data_fails_loudly_on_missing_and_short_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preflight, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "formatted").mkdir(parents=True)
    (tmp_path / "data" / "synthesized").mkdir(parents=True)

    report = Report()
    check_data(report, require_stage3=False)
    names = [c.name for c in report.checks]
    assert "data:exp1_dirty_8k.jsonl" in names
    assert all(c.status == FAIL for c in report.checks)

    # A short file must fail on the row count, not silently pass on existence.
    target = tmp_path / "data" / "formatted" / "exp1_dirty_8k.jsonl"
    target.write_text('{"x": 1}\n' * 10, encoding="utf-8")
    report = Report()
    check_data(report, require_stage3=False)
    short = next(c for c in report.checks if c.name == "data:exp1_dirty_8k.jsonl")
    assert short.status == FAIL
    assert "rows" in short.detail


def test_check_data_passes_with_enough_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preflight, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "formatted").mkdir(parents=True)
    (tmp_path / "data" / "synthesized").mkdir(parents=True)
    for req in preflight.REQUIRED_DATA:
        path = tmp_path / req.path
        path.write_text('{"x": 1}\n' * req.min_rows, encoding="utf-8")

    report = Report()
    check_data(report, require_stage3=False)
    assert all(c.status == PASS for c in report.checks), [c for c in report.checks if c.status != PASS]


def test_check_data_requires_stage3_pools_only_on_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preflight, "PROJECT_ROOT", tmp_path)
    for req in preflight.REQUIRED_DATA:
        path = tmp_path / req.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"x": 1}\n' * req.min_rows, encoding="utf-8")

    relaxed = Report()
    check_data(relaxed, require_stage3=False)
    assert relaxed.failures == []

    strict = Report()
    check_data(strict, require_stage3=True)
    assert {c.name for c in strict.failures} == {
        "data:exp3a_onpolicy_dpo.jsonl",
        "data:grpo_filtered_pool.jsonl",
        "data:grpo_random_pool.jsonl",
    }


def test_check_disk_compares_against_the_threshold() -> None:
    ok = Report()
    check_disk(ok, min_free_gb=0.0)
    assert ok.checks[0].status == PASS

    tight = Report()
    check_disk(tight, min_free_gb=10**7)
    assert tight.checks[0].status == FAIL
    assert "GiB" in tight.checks[0].detail


def test_report_render_lists_every_status() -> None:
    report = Report()
    report.add("a", PASS, "fine")
    report.add("b", FAIL, "broken", "fix it")
    text = report.render()
    assert "[PASS] a" in text
    assert "[FAIL] b" in text
    assert "-> fix it" in text
    assert "1 fail" in text


def test_preflight_main_only_disk_group_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["preflight.py", "--only", "disk", "--min-free-gb", "0"])
    assert preflight.main() == 0


def test_preflight_main_rejects_unknown_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["preflight.py", "--only", "nope"])
    assert preflight.main() == 2


def test_drop_adapter_checkpoints_removes_only_checkpoint_dirs(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    for step in (35, 70):
        ckpt = adapter / f"checkpoint-{step}"
        ckpt.mkdir()
        (ckpt / "adapter_model.safetensors").write_bytes(b"x" * 16)

    removed = _drop_adapter_checkpoints(adapter)

    assert removed == 2
    assert not (adapter / "checkpoint-35").exists()
    assert (adapter / "adapter_model.safetensors").exists()
    assert (adapter / "adapter_config.json").exists()


def test_done_marker_is_a_hidden_file_name() -> None:
    assert DONE_MARKER == ".done"
    assert DONE_MARKER.startswith(".")

def test_check_config_flags_budget_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`sft_arms.unified_max_steps` used to be a key nothing read; it is now a checked invariant."""
    import yaml

    monkeypatch.setattr(preflight, "PROJECT_ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "train_configs").mkdir()
    (tmp_path / "data" / "formatted").mkdir(parents=True)

    experiments = {
        "sft_arms": {"cutoff_len": 3072, "effective_batch_size": 16, "unified_max_steps": 70},
        "sanity_check": {"max_seq_len": 3072},
        "onpolicy": {"num_samples_k": 8},
    }
    (tmp_path / "configs" / "experiments.yaml").write_text(yaml.safe_dump(experiments), encoding="utf-8")

    def write_sft(name: str, max_steps: int | None) -> None:
        cfg = {
            "dataset_path": f"data/formatted/{name}.jsonl",
            "max_seq_len": 3072,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 4,
        }
        if max_steps is None:
            cfg["num_train_epochs"] = 2.0
        else:
            cfg["max_steps"] = max_steps
        (tmp_path / "train_configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        rows = 8000 if "dirty8k" in name else 4000  # arm row floors match REQUIRED_DATA
        (tmp_path / "data" / "formatted" / f"{name}.jsonl").write_text('{"x": 1}\n' * rows, encoding="utf-8")

    write_sft("a800_sft_exp1_dirty8k", None)
    write_sft("a800_sft_exp1_prime_dirty2k", 70)
    write_sft("a800_sft_exp2a_clean2k", 70)
    write_sft("a800_sft_exp2b_mix2k", 90)  # drift: 90 != unified_max_steps 70

    report = Report()
    preflight.check_config(report)
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["cfg:exp2b_mix_2k"] == FAIL
    assert "unified_max_steps" in next(c.detail for c in report.checks if c.name == "cfg:exp2b_mix_2k")
    assert statuses["cfg:exp1_prime_dirty_2k"] == PASS
    assert statuses["cfg:exp1_dirty_8k"] == PASS  # epoch-scheduled arm is allowed


def test_export_base_nothink_writes_generation_config_with_im_end_eos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from scripts import export_base_nothink as exp0
    from tests.test_trl_training_utils import MockHFTokenizer

    snap = tmp_path / "snapshot"
    out = tmp_path / "exp0_base_nothink"
    snap.mkdir()
    (snap / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}', encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"weights")
    (snap / "generation_config.json").write_text('{"eos_token_id": 151643}', encoding="utf-8")

    class SaveableMockTokenizer(MockHFTokenizer):
        eos_token_id = 151645
        pad_token_id = 151643

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.get_vocab().get(tok, -1)

        def save_pretrained(self, save_dir: str) -> None:
            Path(save_dir).joinpath("tokenizer_config.json").write_text(
                json.dumps({"eos_token": self.eos_token, "pad_token": self.pad_token}),
                encoding="utf-8",
            )

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: SaveableMockTokenizer())
    manifest = exp0.export_base_nothink(str(snap), out)

    gen_cfg = json.loads((out / "generation_config.json").read_text(encoding="utf-8"))
    assert gen_cfg["eos_token_id"] == [151645, 151643]
    assert gen_cfg["pad_token_id"] == 151643
    assert manifest["eos_token_ids"] == [151645, 151643]
    assert manifest["init_chatml_embeddings"] is False
    assert (out / ".done").exists()


def test_export_base_nothink_init_chatml_embeddings_is_orthogonal_and_rank1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    from scripts import export_base_nothink as exp0
    from tests.test_trl_training_utils import MockHFTokenizer

    snap = tmp_path / "snapshot"
    out = tmp_path / "exp0_base_chatml_init"
    snap.mkdir()
    (snap / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"], "tie_word_embeddings": true}', encoding="utf-8")
    (snap / "generation_config.json").write_text('{"eos_token_id": 151643}', encoding="utf-8")

    # Build a synthetic vocab matrix where 151644 and 151645 start out collapsed and tiny like Qwen3-4B-Base.
    torch.manual_seed(7)
    vocab_size, hidden_dim = 64, 64
    w = torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16) * (1.2 / (hidden_dim**0.5))
    endoftext_id, im_start_id, im_end_id = 60, 61, 62
    w[endoftext_id] = w[endoftext_id] / w[endoftext_id].norm() * 1.22
    collapsed = torch.ones(hidden_dim, dtype=torch.bfloat16) * (0.35 / (hidden_dim**0.5))
    w[im_start_id] = collapsed
    w[im_end_id] = collapsed
    save_file({"model.embed_tokens.weight": w}, str(snap / "model.safetensors"), metadata={"format": "pt"})
    snap_bytes_before = (snap / "model.safetensors").read_bytes()

    class TinyVocabTok(MockHFTokenizer):
        eos_token_id = im_end_id
        pad_token_id = endoftext_id

        def get_vocab(self) -> dict[str, int]:
            return {
                "<|endoftext|>": endoftext_id,
                "<|im_start|>": im_start_id,
                "<|im_end|>": im_end_id,
            }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.get_vocab().get(tok, -1)

        def save_pretrained(self, save_dir: str) -> None:
            Path(save_dir).joinpath("tokenizer_config.json").write_text(
                json.dumps({"eos_token": self.eos_token, "pad_token": self.pad_token}),
                encoding="utf-8",
            )

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: TinyVocabTok())
    manifest = exp0.export_base_nothink(str(snap), out, init_chatml_embeddings=True, init_seed=42)

    assert manifest["init_chatml_embeddings"] is True
    stats = manifest["chatml_embedding_init"]
    assert stats["im_end"]["higher_other_count"] == 0
    assert stats["im_start"]["higher_other_count"] == 0
    assert abs(stats["cos_im_start_im_end"]) < 0.05
    assert (snap / "model.safetensors").read_bytes() == snap_bytes_before  # never mutate source snapshot

    reloaded = load_file(str(out / "model.safetensors"))["model.embed_tokens.weight"].float()
    assert reloaded[im_end_id].norm().item() == pytest.approx(w[endoftext_id].float().norm().item(), rel=0.02)
