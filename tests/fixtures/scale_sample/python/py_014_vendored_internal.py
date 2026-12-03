"""Internal compatibility helpers vendored from an upstream release."""
import sys

PY_MAJOR = sys.version_info[0]


def is_py3() -> bool:
    """Return True on Python 3 interpreters."""
    return PY_MAJOR >= 3


def to_bytes(value: str) -> bytes:
    """Encode ``value`` as UTF-8."""
    return value.encode("utf-8")
