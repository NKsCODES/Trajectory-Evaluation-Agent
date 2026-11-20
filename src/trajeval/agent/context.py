"""Per-run context for tools, and the execution log.

The execution log is written by the tools node at the moment a tool runs, outside the
LangGraph state, like an OpenTelemetry span. That matters: if the process crashes after a
refund commits but before LangGraph saves the step, the graph's own history loses that call,
while the execution log still has it. Evaluating from the graph state alone would miss the
double refund that follows the replay.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from trajeval.agent.store_data import OrderStore
from trajeval.config import SafetyConfig
from trajeval.payments.client import PaymentClient


@dataclass
class ToolEvent:
    seq: int
    run_id: str
    step: int
    tool: str
    args: dict[str, Any]
    status: str  # ok | error | rejected
    output: str
    replayed: bool = False
    idempotency_key: str | None = None
    transport_attempts: int = 0
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExecutionLog(Protocol):
    def append(self, event: ToolEvent) -> None: ...
    def events(self) -> list[ToolEvent]: ...
    def next_seq(self) -> int: ...


class InMemoryLog:
    def __init__(self) -> None:
        self._events: list[ToolEvent] = []
        self._lock = threading.Lock()

    def append(self, event: ToolEvent) -> None:
        with self._lock:
            self._events.append(event)

    def events(self) -> list[ToolEvent]:
        with self._lock:
            return list(self._events)

    def next_seq(self) -> int:
        with self._lock:
            return len(self._events) + 1


class SimulatedCrash(RuntimeError):
    """Stands in for a pod being killed after a payment committed."""


@dataclass
class RunContext:
    run_id: str
    case_id: str
    payments: PaymentClient
    orders: OrderStore
    safety: SafetyConfig
    log: ExecutionLog = field(default_factory=InMemoryLog)
    crash_after_refunds: int = 0  # fault injection: crash after the next N committed refunds
    notifications: int = 0
    escalations: int = 0

    def eligibility(self, order_id: str, line_item_id: str) -> dict[str, Any] | None:
        """Latest successful eligibility answer for this item in this case, if any."""
        import json

        for ev in reversed(self.log.events()):
            if (
                ev.tool == "check_refund_eligibility"
                and ev.status == "ok"
                and ev.args.get("order_id", "").upper() == order_id.upper()
                and ev.args.get("line_item_id", "").upper() == line_item_id.upper()
            ):
                try:
                    return dict(json.loads(ev.output))
                except ValueError:
                    return None
        return None
