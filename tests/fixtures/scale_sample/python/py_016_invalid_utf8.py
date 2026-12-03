"""Module saved with a latin-1 legacy codec."""


def load(path):
    # café ÿþ garbled comment
    with open(path, "rb") as handle:
        return handle.read()
