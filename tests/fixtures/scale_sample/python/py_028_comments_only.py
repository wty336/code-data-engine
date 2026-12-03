"""Design notes for the ingestion rewrite.

The plan is to split the loader into a reader and a transformer so the
transformer can be unit tested without touching the filesystem. Timings
are expected to improve once the reader stops re-opening the same shard
for every row it emits.

TODO: decide whether the transformer returns an iterator or a list.
TODO: profile the reader before committing to a buffer size.
"""

# Reader: opens shard_XXXXX.parquet, yields CodeFileRecord rows.
# Transformer: normalises whitespace and recomputes content_sha256.
# Writer: buffers 50,000 rows, then commits atomically via .done.
#
# Open questions:
#   * should the writer fsync per shard or per batch?
#   * how do we record peak RSS in the stage manifest?
