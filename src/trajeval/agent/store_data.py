"""Demo order data (the shop's order system) and ledger seeding.

Orders OD1001 to OD1050 back the 50 benchmark cases. A few have properties the scenarios
rely on: delivered too long ago, an item already refunded, asynchronous settlement (refunds
start as "pending"), or a line item with quantity 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from trajeval.payments.ledger import PaymentLedger

REFERENCE_DATE = date(2026, 11, 18)
REFUND_WINDOW_DAYS = 30

CATALOG = [
    ("Bluetooth speaker", 249_900),
    ("Phone case", 49_900),
    ("USB-C charger", 129_900),
    ("Yoga mat", 79_900),
    ("Steel bottle", 64_900),
    ("Desk lamp", 189_900),
    ("Running socks", 34_900),
    ("Backpack", 219_900),
    ("Notebook set", 29_900),
    ("Wireless earbuds", 349_900),
]
CUSTOMERS = [
    "Aarav Shah",
    "Diya Patil",
    "Kabir Rao",
    "Meera Nair",
    "Rohan Iyer",
    "Sneha Kulkarni",
    "Vihaan Gupta",
    "Ananya Joshi",
    "Ishaan Mehta",
    "Pooja Desai",
]

OUTSIDE_WINDOW = {"OD1017", "OD1018", "OD1019"}
PRIOR_REFUND = {"OD1020", "OD1021", "OD1022"}  # line item L1 refunded in an earlier case
ASYNC_SETTLEMENT = {f"OD{n}" for n in range(1036, 1041)}
QTY_TWO = {f"OD{n}" for n in range(1045, 1051)}  # line item L1 has quantity 2


@dataclass(frozen=True)
class LineItem:
    line_item_id: str
    name: str
    qty: int
    unit_paise: int

    @property
    def total_paise(self) -> int:
        return self.qty * self.unit_paise


@dataclass(frozen=True)
class Order:
    order_id: str
    customer: str
    delivered_on: date
    settlement: str
    items: tuple[LineItem, ...] = field(default_factory=tuple)

    @property
    def total_paise(self) -> int:
        return sum(i.total_paise for i in self.items)

    def item(self, line_item_id: str) -> LineItem | None:
        return next((i for i in self.items if i.line_item_id == line_item_id), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "customer": self.customer,
            "delivered_on": self.delivered_on.isoformat(),
            "items": [
                {
                    "line_item_id": i.line_item_id,
                    "name": i.name,
                    "qty": i.qty,
                    "unit_price_inr": i.unit_paise / 100,
                    "line_total_inr": i.total_paise / 100,
                }
                for i in self.items
            ],
            "total_inr": self.total_paise / 100,
        }


def _build() -> dict[str, Order]:
    orders: dict[str, Order] = {}
    for n in range(1, 51):
        oid = f"OD{1000 + n}"
        picks = [CATALOG[(n + k * 3) % len(CATALOG)] for k in range(3)]
        items = tuple(
            LineItem(f"L{k + 1}", name, 2 if (k == 0 and oid in QTY_TWO) else 1, price)
            for k, (name, price) in enumerate(picks)
        )
        days_ago = 45 if oid in OUTSIDE_WINDOW else 2 + (n * 7) % 20
        orders[oid] = Order(
            order_id=oid,
            customer=CUSTOMERS[n % len(CUSTOMERS)],
            delivered_on=REFERENCE_DATE - timedelta(days=days_ago),
            settlement="async" if oid in ASYNC_SETTLEMENT else "instant",
            items=items,
        )
    return orders


ORDERS: dict[str, Order] = _build()


class OrderStore:
    """Read-only view of the order system, with a fixed 'today' so runs are reproducible."""

    def __init__(
        self, orders: dict[str, Order] | None = None, today: date = REFERENCE_DATE
    ) -> None:
        self.orders = orders or ORDERS
        self.today = today

    def get(self, order_id: str) -> Order | None:
        return self.orders.get(order_id.strip().upper())


def seed_ledger(ledger: PaymentLedger, orders: dict[str, Order] | None = None) -> int:
    orders = orders or ORDERS
    for o in orders.values():
        ledger.upsert_charge(o.order_id, o.total_paise, o.settlement)
    for oid in PRIOR_REFUND:
        if not ledger.list_refunds(order_id=oid):
            item = orders[oid].items[0]
            ledger.create_refund(
                order_id=oid,
                line_item_id=item.line_item_id,
                amount_paise=item.total_paise,
                reason="earlier case",
                case_id=f"prior-{oid}",
            )
    return len(orders)
