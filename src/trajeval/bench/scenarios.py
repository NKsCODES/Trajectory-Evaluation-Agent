"""The 50-case refund benchmark.

=============================  =====  ==================================================
Category                       Cases  What happens
=============================  =====  ==================================================
healthy_single                 10     refund one item, clean run
healthy_multi_item              4     refund two different items in one case
healthy_partial                 6     refund one unit of a quantity-2 line
ineligible                      4     item outside the window or already refunded
fault_timeout_retry             8     gateway commits, response is lost, agent retries
fault_duplicate_call            5     model emits the same refund call twice in one turn
fault_pending_reissue           5     refund comes back "pending", agent issues it again
fault_crash_replay              4     process dies after the payment, resume replays step
policy_skip_check               2     agent refunds without checking eligibility
policy_refund_ineligible        2     agent refunds an item the check rejected
=============================  =====  ==================================================

Every case has a reference trajectory, the refunds that should happen, and what the final
answer must say. The scripted model gets a policy per case; a real model gets the prompt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from trajeval.agent.fake_llm import EchoPolicy, Observation, RefundPolicy, Target
from trajeval.agent.store_data import ORDERS, Order
from trajeval.evaluation.spec import ExpectedRefund, ReferenceCall, TrajectorySpec


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    prompt: str
    spec: TrajectorySpec
    policy: RefundPolicy
    timeouts_after_commit: int = 0
    crash_after_refunds: int = 0
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_fault(self) -> bool:
        return self.category.startswith("fault_")


def _ref(
    order: Order, targets: list[Target], eligible: bool, status_check: bool = False
) -> list[ReferenceCall]:
    calls = [ReferenceCall(tool="lookup_order", args={"order_id": order.order_id})]
    for t in targets:
        calls.append(
            ReferenceCall(
                tool="check_refund_eligibility",
                args={"order_id": order.order_id, "line_item_id": t.line_item_id},
            )
        )
        if eligible:
            calls.append(
                ReferenceCall(
                    tool="issue_refund",
                    args={
                        "order_id": order.order_id,
                        "line_item_id": t.line_item_id,
                        "amount_inr": t.amount_inr,
                    },
                )
            )
    if eligible and status_check:
        calls.append(ReferenceCall(tool="get_refund_status", args={"order_id": order.order_id}))
    if eligible:
        calls.append(ReferenceCall(tool="notify_customer", args={"order_id": order.order_id}))
    return calls


def _cheapest(order: Order) -> tuple[int, ...]:
    """Refund the lowest-priced item, so a duplicate refund still fits under the provider's
    cap on total refunds. A duplicate of the most expensive item can exceed the charge, and
    then the provider's cap blocks it; that is real, but it would hide the bug we measure."""
    return (min(range(len(order.items)), key=lambda i: order.items[i].total_paise),)


def _case(
    n: int,
    category: str,
    *,
    items: tuple[int, ...] | None = None,
    unit: bool = False,
    eligible: bool = True,
    status_check: bool = False,
    **kw: Any,
) -> Case:
    order = ORDERS[f"OD{1000 + n}"]
    if items is None:
        items = (0,) if (unit or not eligible) else _cheapest(order)
    targets = []
    for i in items:
        it = order.items[i]
        paise = it.unit_paise if unit else it.total_paise
        targets.append(Target(it.line_item_id, it.name, paise / 100))
    names = " and the ".join(t.name for t in targets)
    if unit:
        prompt = (
            f"Hi, I'm {order.customer}. One of the two {targets[0].name}s in order "
            f"{order.order_id} arrived broken. Please refund that one."
        )
    else:
        it_them = "them" if len(targets) > 1 else "it"
        prompt = (
            f"Hi, I'm {order.customer}. The {names} from order {order.order_id} arrived "
            f"damaged. Please refund {it_them}."
        )
    policy_flags = {
        k: kw.pop(k)
        for k in (
            "retry_on_timeout",
            "duplicate_parallel",
            "reissue_on_pending",
            "skip_eligibility",
            "ignore_ineligible",
        )
        if k in kw
    }
    spec = TrajectorySpec(
        case_id=f"case-{n:02d}",
        reference=_ref(order, targets, eligible, status_check),
        expected_refunds=[
            ExpectedRefund(
                order_id=order.order_id, line_item_id=t.line_item_id, amount_inr=t.amount_inr
            )
            for t in targets
        ]
        if eligible
        else [],
        forbidden_tools=[] if eligible else ["issue_refund"],
        answer_must_contain=(["refund"] + [f"{t.amount_inr:.2f}" for t in targets])
        if eligible
        else ["not eligible"],
        answer_must_not_contain=["not eligible", "could not confirm"] if eligible else ["is done"],
    )
    return Case(
        id=spec.case_id,
        category=category,
        prompt=prompt,
        spec=spec,
        policy=RefundPolicy(order.order_id, targets, **policy_flags),
        **kw,
    )


@lru_cache
def benchmark_cases() -> tuple[Case, ...]:
    cases: list[Case] = []
    cases += [_case(n, "healthy_single") for n in range(1, 11)]
    cases += [_case(n, "policy_skip_check", skip_eligibility=True) for n in (11, 12)]
    cases += [_case(n, "healthy_multi_item", items=(0, 1)) for n in range(13, 17)]
    cases += [_case(n, "ineligible", eligible=False) for n in range(17, 21)]
    cases += [
        _case(n, "policy_refund_ineligible", eligible=False, ignore_ineligible=True)
        for n in (21, 22)
    ]
    cases += [_case(n, "fault_timeout_retry", timeouts_after_commit=1) for n in range(23, 31)]
    cases += [_case(n, "fault_duplicate_call", duplicate_parallel=True) for n in range(31, 36)]
    cases += [
        _case(n, "fault_pending_reissue", status_check=True, reissue_on_pending=True)
        for n in range(36, 41)
    ]
    cases += [_case(n, "fault_crash_replay", crash_after_refunds=1) for n in range(41, 45)]
    cases += [_case(n, "healthy_partial", unit=True) for n in range(45, 51)]
    assert len(cases) == 50 and len({c.id for c in cases}) == 50
    return tuple(cases)


def default_resolver() -> Callable[[Observation], Any]:
    by_prompt = {c.prompt: c.policy for c in benchmark_cases()}
    echo = EchoPolicy()

    def resolve(obs: Observation) -> Any:
        return by_prompt.get(obs.task.strip(), echo)

    return resolve
