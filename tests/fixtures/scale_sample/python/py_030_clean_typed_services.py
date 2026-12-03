"""Ledger services wired through small structural protocols."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


class LedgerStore(Protocol):
    """Persistence boundary for ledger entries."""

    def append(self, entry: "Entry") -> None:
        """Persist one entry."""
        ...

    def balance(self, account: str) -> Decimal:
        """Return the current balance for ``account``."""
        ...


@dataclass(frozen=True)
class Entry:
    """An immutable debit or credit."""

    account: str
    amount: Decimal
    memo: str

    def __post_init__(self) -> None:
        if self.amount == 0:
            raise ValueError("amount must be non zero")
        if not self.memo.strip():
            raise ValueError("memo must not be blank")


class TransferService:
    """Move money between two accounts atomically from the caller's view."""

    def __init__(self, store: LedgerStore) -> None:
        self._store = store

    def transfer(self, source: str, target: str, amount: Decimal) -> None:
        """Debit ``source`` and credit ``target`` by ``amount``."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        if self._store.balance(source) < amount:
            raise ValueError(f"insufficient funds on {source!r}")
        self._store.append(Entry(source, -amount, f"transfer to {target}"))
        self._store.append(Entry(target, amount, f"transfer from {source}"))
