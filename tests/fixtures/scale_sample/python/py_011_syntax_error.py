"""Configuration defaults that were only half written before the disk filled up."""


DEFAULTS = {
    "shard_size": 50_000,
    "compression": "zstd",
    "max_line_len": 1_000,
    "dedup_threshold": 0.8,
    "min_alpha_frac": 0.25,
