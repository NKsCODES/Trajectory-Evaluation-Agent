"""What a correct trajectory looks like for one case."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

DEFAULT_ORDER = [
    ("lookup_order", "check_refund_eligibility"),
    ("check_refund_eligibility", "issue_refund"),
    ("issue_refund", "notify_customer"),
]


class ExpectedRefund(BaseModel):
    order_id: str
    line_item_id: str
    amount_inr: float


class ReferenceCall(BaseModel):
    tool: str
    args: dict[str, Any] = {}  # key arguments that must match; others are ignored


class TrajectorySpec(BaseModel):
    case_id: str
    reference: list[ReferenceCall] = Field(..., description="The ideal trajectory.")
    expected_refunds: list[ExpectedRefund] = []
    forbidden_tools: list[str] = []
    order_constraints: list[tuple[str, str]] = Field(default_factory=lambda: list(DEFAULT_ORDER))
    max_calls: dict[str, int] = Field(default_factory=lambda: {"notify_customer": 1})
    answer_must_contain: list[str] = []
    answer_must_not_contain: list[str] = []

    @property
    def required_tools(self) -> set[str]:
        return {c.tool for c in self.reference}

    def expected_count(self, tool: str) -> int:
        return sum(1 for c in self.reference if c.tool == tool)
