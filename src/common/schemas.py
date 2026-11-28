from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CodeSample(BaseModel):
    id: str
    source: str
    instruction: str
    response: str
    extracted_code: str = ""
    prompt_tokens: int = 0
    response_tokens: int = 0
    quality_score: float | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class SynthesisRecord(BaseModel):
    slot_id: str
    mode: str = "simula_xcoder"
    taxonomy_path: str = ""
    mix_tag: str | None = None
    difficulty: str = "medium"
    problem_statement: str = ""
    entry_point: str = ""
    reference_response: str = ""
    reference_solution: str = ""
    unit_tests: str = ""
    tests_locked: bool = True
    ast_audit: dict[str, Any] = Field(default_factory=dict)
    sandbox_round0: dict[str, Any] = Field(default_factory=dict)
    sandbox_round1: dict[str, Any] = Field(default_factory=dict)
    quality_gate: dict[str, Any] = Field(default_factory=dict)
