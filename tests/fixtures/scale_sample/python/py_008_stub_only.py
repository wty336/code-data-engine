"""Typing stubs for the optional CUDA backend."""


def allocate(size: int) -> int:
    ...


def free(handle: int) -> None:
    ...


def synchronize() -> None:
    raise NotImplementedError


class Context:
    """Opaque handle to a runtime context."""

    def enter(self) -> None:
        pass

    def exit(self) -> None:
        pass
