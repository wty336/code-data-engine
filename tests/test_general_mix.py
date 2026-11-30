from __future__ import annotations

from src.formatting.general_mix import (
    GeneralSample,
    filter_and_decontaminate_general,
    is_non_code_non_math_english,
)


def test_non_code_non_math_english_filter_rejects_code_math_and_non_english() -> None:
    assert is_non_code_non_math_english(
        "Explain three practical tips for organizing a productive morning routine.",
        "Start by preparing your to-do list the night before, hydrate upon waking, and block thirty minutes for deep focus.",
    )
    assert not is_non_code_non_math_english(
        "Write a Python function to reverse a linked list.",
        "Here is the code:\n```python\ndef rev(x): return x[::-1]\n```",
    )
    assert not is_non_code_non_math_english(
        "Solve the integral \\int_0^1 x^2 dx and compute the final equation.",
        "Using power rule we obtain 1/3.",
    )
    assert not is_non_code_non_math_english(
        "请帮我写一篇关于春天的散文。",
        "春天的风轻轻吹过田野，万物复苏。",
    )
    assert not is_non_code_non_math_english(
        "¿Para qué sirven las variables de código en la programación?",
        "Las variables sirven para guardar y modificar datos en un programa.",
    )
    assert not is_non_code_non_math_english(
        "Escribe un resumen corto sobre la historia del cine para estudiantes.",
        "El cine evoluciono desde los hermanos Lumiere con nuevas tecnicas de narracion visual para el publico.",
    )


def test_general_mix_decontaminates_gsm8k_mmlu_10gram_and_samples_deterministically() -> None:
    contaminated_prompt = (
        "Janet ducks lay sixteen eggs per day and she eats three for breakfast every morning "
        "and bakes muffins for her friends every day."
    )
    eval_texts = [
        "Janet ducks lay sixteen eggs per day and she eats three for breakfast every morning and bakes muffins."
    ]
    candidates = [
        GeneralSample(
            id="bad_code",
            source="tulu3",
            instruction="Write a Python script using def solve(): pass",
            response="```python\ndef solve():\n    return 1\n```",
        ),
        GeneralSample(
            id="bad_decontam",
            source="tulu3",
            instruction=contaminated_prompt,
            response="She has plenty of fresh eggs left over each morning to share with her neighbors and bake sweet treats.",
        ),
    ]
    for i in range(10):
        candidates.append(
            GeneralSample(
                id=f"clean_{i:02d}",
                source="tulu3",
                instruction=f"Summarize key leadership principles for collaborative team project number {i} in daily work.",
                response=f"Clear communication, shared goals, and timely feedback are essential for project {i} to succeed smoothly.",
            )
        )

    res_a = filter_and_decontaminate_general(
        candidates=candidates,
        eval_reference_texts=eval_texts,
        target_count=5,
        ngram_n=10,
        seed=42,
    )
    res_b = filter_and_decontaminate_general(
        candidates=candidates,
        eval_reference_texts=eval_texts,
        target_count=5,
        ngram_n=10,
        seed=42,
    )
    assert [s.id for s in res_a.kept] == [s.id for s in res_b.kept]
    assert len(res_a.kept) == 5
    assert all(s.id.startswith("clean_") for s in res_a.kept)
    assert res_a.stats["decontam_dropped"] == 1
    assert res_a.stats["domain_or_lang_dropped"] == 1
