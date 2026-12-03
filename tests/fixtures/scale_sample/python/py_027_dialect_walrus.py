"""Stream parsing helpers exercised by the walrus operator."""
from collections.abc import Iterator


def read_nonempty(lines: Iterator[str]) -> Iterator[str]:
    """Yield stripped lines, skipping blanks, using the walrus operator."""
    while chunk := next(lines, ""):
        stripped = chunk.strip()
        if stripped:
            yield stripped


def chunked(values: list[int], size: int, /) -> list[list[int]]:
    """Split ``values`` into consecutive chunks of at most ``size`` items."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [values[index : index + size] for index in range(0, len(values), size)]


def first_negative(values: list[int]) -> int | None:
    """Return the first negative value, or None when the list is non negative."""
    if any(found < 0 for found in values):
        return next(value for value in values if value < 0)
    return None
