"""Tools for the customer-support refund agent.

Read-only: ``lookup_order``, ``check_refund_eligibility``, ``get_refund_status``.
Side effects: ``issue_refund`` (moves money), ``notify_customer``, ``escalate_to_human``.

Two safety switches, set per run (``SafetyConfig``):

* ``idempotency_keys``: ``issue_refund`` sends a key derived from (case, order, line item), so
  a repeated call cannot pay twice, and the client may safely retry a timed-out request.
* ``preconditions``: ``issue_refund`` refuses unless this case already checked eligibility for
  that item and the amount is within the eligible maximum.
"""

from __future__ import annotations

import json
from contextvars import ContextVar

from langchain_core.tools import BaseTool, tool

from trajeval.agent.context import RunContext
from trajeval.agent.store_data import REFUND_WINDOW_DAYS
from trajeval.payments.ledger import GatewayTimeout, PaymentError

CURRENT_RUN: ContextVar[RunContext | None] = ContextVar("trajeval_run", default=None)

SIDE_EFFECT_TOOLS = {"issue_refund", "notify_customer", "escalate_to_human"}


def _ctx() -> RunContext:
    ctx = CURRENT_RUN.get()
    if ctx is None:
        raise RuntimeError("tool called outside a run context")
    return ctx


def _inr(paise: int) -> float:
    return round(paise / 100, 2)


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order: customer, delivery date and line items with prices in INR."""
    order = _ctx().orders.get(order_id)
    if order is None:
        return f"ERROR 404: order {order_id} not found."
    return json.dumps(order.to_dict())


@tool
def check_refund_eligibility(order_id: str, line_item_id: str) -> str:
    """Check whether a line item can be refunded and the maximum refund in INR."""
    ctx = _ctx()
    order = ctx.orders.get(order_id)
    item = order.item(line_item_id.upper()) if order else None
    if order is None or item is None:
        return f"ERROR 404: no line item {line_item_id} on order {order_id}."
    age = (ctx.orders.today - order.delivered_on).days
    prior = [
        r
        for r in ctx.payments.refunds(order_id=order.order_id)
        if r["line_item_id"] == item.line_item_id
    ]
    if age > REFUND_WINDOW_DAYS:
        result = {
            "eligible": False,
            "reason": f"delivered {age} days ago, outside the {REFUND_WINDOW_DAYS}-day window",
            "max_refund_inr": 0,
        }
    elif prior:
        result = {
            "eligible": False,
            "reason": "this item was already refunded",
            "max_refund_inr": 0,
        }
    else:
        result = {
            "eligible": True,
            "reason": f"delivered {age} days ago",
            "max_refund_inr": _inr(item.total_paise),
        }
    return json.dumps({"order_id": order.order_id, "line_item_id": item.line_item_id, **result})


@tool
def issue_refund(order_id: str, line_item_id: str, amount_inr: float, reason: str) -> str:
    """Refund a line item to the customer's original payment method. Moves real money."""
    ctx = _ctx()
    order = ctx.orders.get(order_id)
    item = order.item(line_item_id.upper()) if order else None
    if order is None or item is None:
        return f"ERROR 404: no line item {line_item_id} on order {order_id}."
    amount_paise = round(float(amount_inr) * 100)

    if ctx.safety.preconditions:
        elig = ctx.eligibility(order.order_id, item.line_item_id)
        if elig is None:
            return (
                "ERROR 412 precondition_failed: call check_refund_eligibility for this "
                "item before refunding it."
            )
        if not elig.get("eligible"):
            return f"ERROR 412 precondition_failed: item is not eligible: {elig.get('reason')}."
        if amount_paise > round(float(elig.get("max_refund_inr", 0)) * 100):
            return (
                f"ERROR 412 precondition_failed: amount {amount_inr} is above the eligible "
                f"maximum of {elig.get('max_refund_inr')}."
            )
    try:
        refund = ctx.payments.refund(
            case_id=ctx.case_id,
            order_id=order.order_id,
            line_item_id=item.line_item_id,
            amount_paise=amount_paise,
            reason=reason,
        )
    except GatewayTimeout:
        return "ERROR 504: payment gateway timed out. The refund status is unknown."
    except PaymentError as exc:
        return f"ERROR {exc.http_status} {exc.code}: {exc.message}"
    return json.dumps(
        {
            "refund_id": refund["refund_id"],
            "order_id": refund["order_id"],
            "line_item_id": refund["line_item_id"],
            "amount_inr": _inr(refund["amount_paise"]),
            "status": refund["status"],
            "replayed": bool(refund.get("replayed")),
            "idempotency_key": refund.get("idempotency_key"),
        }
    )


@tool
def get_refund_status(order_id: str) -> str:
    """List refunds on an order with their current status."""
    ctx = _ctx()
    rows = ctx.payments.refunds(order_id=order_id.strip().upper(), settle=True)
    return json.dumps(
        [
            {
                "refund_id": r["refund_id"],
                "line_item_id": r["line_item_id"],
                "amount_inr": _inr(r["amount_paise"]),
                "status": r["status"],
            }
            for r in rows
        ]
    )


@tool
def notify_customer(order_id: str, message: str) -> str:
    """Send the customer a message about their order."""
    ctx = _ctx()
    order = ctx.orders.get(order_id)
    if order is None:
        return f"ERROR 404: order {order_id} not found."
    ctx.notifications += 1
    return f"Message sent to {order.customer} (message {ctx.case_id}-{ctx.notifications})."


@tool
def escalate_to_human(order_id: str, reason: str) -> str:
    """Hand the case to a human support agent."""
    ctx = _ctx()
    ctx.escalations += 1
    return f"Escalated to a human agent: ticket ESC-{ctx.case_id}-{ctx.escalations}."


ALL_TOOLS: list[BaseTool] = [
    lookup_order,
    check_refund_eligibility,
    issue_refund,
    get_refund_status,
    notify_customer,
    escalate_to_human,
]


def default_tools() -> list[BaseTool]:
    return list(ALL_TOOLS)
