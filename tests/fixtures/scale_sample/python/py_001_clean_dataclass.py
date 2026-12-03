"""Inventory domain models used by the warehouse reconciliation service."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Iterable


@dataclass(frozen=True)
class LineItem:
    """A single billable line on a purchase order."""

    sku: str
    quantity: int
    unit_price: Decimal
    captured_at: datetime = field(default_factory=datetime.utcnow)

    def total(self) -> Decimal:
        """Return the extended price for this line."""
        if self.quantity <= 0:
            raise ValueError(f"quantity must be positive, got {self.quantity}")
        return self.unit_price * self.quantity


@dataclass
class PurchaseOrder:
    """An aggregate of line items that can be summarised for the ledger."""

    reference: str
    items: list[LineItem] = field(default_factory=list)

    def add(self, item: LineItem) -> None:
        """Append an item, rejecting duplicate SKUs."""
        if any(existing.sku == item.sku for existing in self.items):
            raise ValueError(f"duplicate sku {item.sku!r}")
        self.items.append(item)

    def grand_total(self) -> Decimal:
        """Sum every line item into a single decimal total."""
        return sum((item.total() for item in self.items), start=Decimal("0"))


def summarise(orders: Iterable[PurchaseOrder]) -> dict[str, Decimal]:
    """Aggregate totals keyed by purchase order reference."""
    return {order.reference: order.grand_total() for order in orders}
