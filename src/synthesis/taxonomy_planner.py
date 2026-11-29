from __future__ import annotations

import math
import random
from dataclasses import dataclass

TAXONOMY_TREE: dict[str, list[str]] = {
    "algorithms_data_structures": [
        "algorithms_data_structures/sliding_window_two_pointers",
        "algorithms_data_structures/binary_search_monotonic",
        "algorithms_data_structures/dynamic_programming_1d_2d",
        "algorithms_data_structures/graph_bfs_dfs_topo",
        "algorithms_data_structures/shortest_path_union_find",
        "algorithms_data_structures/heap_priority_scheduling",
        "algorithms_data_structures/interval_sweep_line",
        "algorithms_data_structures/tree_trie_recursion",
        "algorithms_data_structures/backtracking_combinatorics",
    ],
    "text_data_parsing": [
        "text_data_parsing/regex_structured_extraction",
        "text_data_parsing/log_window_aggregation",
        "text_data_parsing/csv_tsv_quoting_edge_cases",
        "text_data_parsing/ini_toml_config_parser",
        "text_data_parsing/markdown_template_rendering",
        "text_data_parsing/nested_bracket_expression_eval",
        "text_data_parsing/semver_url_uri_normalization",
        "text_data_parsing/diff_patch_line_alignment",
        "text_data_parsing/unicode_whitespace_sanitization",
    ],
    "python_stdlib_engineering": [
        "python_stdlib_engineering/collections_counter_deque_cache",
        "python_stdlib_engineering/itertools_streaming_batching",
        "python_stdlib_engineering/datetime_timezone_calendar",
        "python_stdlib_engineering/functools_memoization_dispatch",
        "python_stdlib_engineering/json_schema_nested_transform",
        "python_stdlib_engineering/decimal_fractions_financial_math",
        "python_stdlib_engineering/bisect_sorted_index_maintenance",
        "python_stdlib_engineering/state_machine_protocol_codec",
        "python_stdlib_engineering/rate_limiter_token_bucket",
    ],
}

CROSS_BRANCH_MIX_TAGS: list[str] = [
    "with_collections_counter",
    "with_heapq_tie_breaking",
    "with_bisect_incremental_lookup",
    "with_strict_input_validation",
    "with_streaming_iterator_support",
    "with_deterministic_canonical_sorting",
    "with_nested_edge_case_empty_inputs",
    "with_datetime_window_bucketing",
    "with_regex_precompiled_matching",
    "with_decimal_exact_precision",
    "with_cycle_or_duplicate_detection",
    "with_custom_dataclass_or_typed_output",
]


@dataclass(frozen=True)
class SynthesisSlot:
    slot_id: str
    mode: str
    taxonomy_path: str
    mix_tag: str | None
    difficulty: str


def all_taxonomy_leaves() -> list[str]:
    return [leaf for sub in TAXONOMY_TREE.values() for leaf in sub]


def plan_simula_slots(
    num_slots: int,
    mix_ratio: float = 0.40,
    difficulty_weights: dict[str, float] | None = None,
    seed: int = 42,
    id_prefix: str = "synth",
) -> list[SynthesisSlot]:
    if num_slots <= 0:
        return []
    weights = difficulty_weights or {"easy": 0.10, "medium": 0.45, "hard": 0.45}
    diff_labels = list(weights.keys())
    diff_probs = [float(weights[k]) for k in diff_labels]

    rng = random.Random(seed)
    leaves = all_taxonomy_leaves()

    # Round-robin leaf assignment guarantees balanced coverage across all 27 leaves
    assigned_leaves = [leaves[i % len(leaves)] for i in range(num_slots)]
    rng.shuffle(assigned_leaves)

    slots: list[SynthesisSlot] = []
    for idx, leaf in enumerate(assigned_leaves):
        use_mix = rng.random() < mix_ratio
        mix_tag = rng.choice(CROSS_BRANCH_MIX_TAGS) if use_mix else None
        difficulty = rng.choices(diff_labels, weights=diff_probs, k=1)[0]
        slots.append(
            SynthesisSlot(
                slot_id=f"{id_prefix}_{idx:05d}",
                mode="simula_xcoder",
                taxonomy_path=leaf,
                mix_tag=mix_tag,
                difficulty=difficulty,
            )
        )
    return slots


def plan_naive_slots(
    num_slots: int,
    difficulty_weights: dict[str, float] | None = None,
    seed: int = 42,
) -> list[SynthesisSlot]:
    if num_slots <= 0:
        return []
    weights = difficulty_weights or {"easy": 0.10, "medium": 0.45, "hard": 0.45}
    diff_labels = list(weights.keys())
    diff_probs = [float(weights[k]) for k in diff_labels]
    rng = random.Random(seed + 1000)

    return [
        SynthesisSlot(
            slot_id=f"naive_{idx:05d}",
            mode="naive_baseline",
            taxonomy_path="generic_python",
            mix_tag=None,
            difficulty=rng.choices(diff_labels, weights=diff_probs, k=1)[0],
        )
        for idx in range(num_slots)
    ]


def compute_recommended_slots(target_final: int, pilot_retention_rate: float, safety_cap_multiplier: int = 10) -> int:
    if pilot_retention_rate <= 0.0:
        return target_final * safety_cap_multiplier
    return min(math.ceil(target_final / pilot_retention_rate), target_final * safety_cap_multiplier)
