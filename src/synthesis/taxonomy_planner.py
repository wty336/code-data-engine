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

# Wave 2 orthogonal expansion: 3 new domains x 9 leaves (27 leaves disjoint from Wave 1)
TAXONOMY_TREE_V2: dict[str, list[str]] = {
    "numerical_scientific_geometry": [
        "numerical_scientific_geometry/computational_geometry_convex_hull",
        "numerical_scientific_geometry/sparse_matrix_linear_algebra",
        "numerical_scientific_geometry/signal_smoothing_peak_detection",
        "numerical_scientific_geometry/numerical_root_finding_integration",
        "numerical_scientific_geometry/markov_chain_probability_transitions",
        "numerical_scientific_geometry/modular_arithmetic_polynomials",
        "numerical_scientific_geometry/grid_spatial_indexing_voronoi",
        "numerical_scientific_geometry/timeseries_ewma_anomaly_detection",
        "numerical_scientific_geometry/lossless_compression_huffman_lz77",
    ],
    "systems_compiler_simulation": [
        "systems_compiler_simulation/mini_lexer_recursive_descent_parser",
        "systems_compiler_simulation/stack_bytecode_vm_interpreter",
        "systems_compiler_simulation/cron_schedule_next_fire_time",
        "systems_compiler_simulation/buddy_slab_memory_allocator_sim",
        "systems_compiler_simulation/discrete_event_queue_simulation",
        "systems_compiler_simulation/dag_parallel_build_scheduler",
        "systems_compiler_simulation/vcs_commit_dag_three_way_merge",
        "systems_compiler_simulation/cidr_longest_prefix_route_table",
        "systems_compiler_simulation/consistent_hashing_shard_ring",
    ],
    "domain_applied_algorithms": [
        "domain_applied_algorithms/limit_order_book_matching_engine",
        "domain_applied_algorithms/shift_rostering_constraint_checker",
        "domain_applied_algorithms/rbac_abac_policy_evaluator",
        "domain_applied_algorithms/dna_rna_sequence_motif_alignment",
        "domain_applied_algorithms/spreadsheet_formula_dependency_eval",
        "domain_applied_algorithms/grid_puzzle_board_rule_verifier",
        "domain_applied_algorithms/bipartite_matching_max_flow",
        "domain_applied_algorithms/ranking_fusion_rrf_ndcg_metrics",
        "domain_applied_algorithms/double_entry_ledger_reconciliation",
    ],
}

# 18 orthogonal application domain contexts injected in Wave 2 to break leaf semantic saturation
DOMAIN_CONTEXTS: list[str] = [
    "airline_flight_gate_operations",
    "hospital_triage_ward_scheduling",
    "smart_grid_energy_load_balancing",
    "warehouse_robot_fleet_dispatch",
    "ecommerce_fraud_risk_scoring",
    "satellite_telemetry_packet_pipeline",
    "genomics_sequencing_qc_pipeline",
    "database_query_cost_optimizer",
    "kubernetes_pod_placement_controller",
    "autonomous_drone_geofence_routing",
    "climate_sensor_mesh_calibration",
    "digital_audio_beat_quantization",
    "supply_chain_cold_storage_audit",
    "multiplayer_game_matchmaking_elo",
    "cdn_edge_cache_invalidation",
    "library_catalog_citation_graph",
    "transit_rail_timetable_signaling",
    "insurance_claims_actuarial_batching",
]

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
    domain_context: str | None = None


def all_taxonomy_leaves(version: str = "v1") -> list[str]:
    if version == "v1":
        return [leaf for sub in TAXONOMY_TREE.values() for leaf in sub]
    if version == "v2":
        return [leaf for sub in TAXONOMY_TREE_V2.values() for leaf in sub]
    if version == "all":
        return all_taxonomy_leaves("v1") + all_taxonomy_leaves("v2")
    raise ValueError(f"Unsupported taxonomy version: {version}")


def plan_simula_slots(
    num_slots: int,
    mix_ratio: float = 0.40,
    difficulty_weights: dict[str, float] | None = None,
    seed: int = 42,
    id_prefix: str = "synth",
    taxonomy_version: str = "v1",
) -> list[SynthesisSlot]:
    if num_slots <= 0:
        return []
    weights = difficulty_weights or {"easy": 0.10, "medium": 0.45, "hard": 0.45}
    diff_labels = list(weights.keys())
    diff_probs = [float(weights[k]) for k in diff_labels]

    rng = random.Random(seed)
    leaves = all_taxonomy_leaves(taxonomy_version)

    # Round-robin leaf assignment guarantees balanced coverage across all leaves
    assigned_leaves = [leaves[i % len(leaves)] for i in range(num_slots)]
    rng.shuffle(assigned_leaves)

    use_domain_contexts = taxonomy_version in {"v2", "all"}
    assigned_domains: list[str | None] = [None] * num_slots
    if use_domain_contexts:
        # Pair each leaf with distinct domain contexts via shifted stride to maximize (leaf, domain) uniqueness
        assigned_domains = [DOMAIN_CONTEXTS[(i + (i // len(leaves))) % len(DOMAIN_CONTEXTS)] for i in range(num_slots)]
        rng.shuffle(assigned_domains)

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
                domain_context=assigned_domains[idx],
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
