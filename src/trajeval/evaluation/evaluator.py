"""Trajectory evaluator.

Two layers:

1. **Invariants** need no reference and run on every production trace (online evaluation):
   no item refunded twice, no refund without an eligibility check, no refund of an ineligible
   item or above its eligible amount, the trace agrees with the ledger, and the final answer
   does not claim a refund that never happened.

2. **Reference checks** compare against a ``TrajectorySpec`` (offline evaluation, CI):
   tool-call accuracy (right tools, right order, right counts), call-level precision and
   recall, an ``agentevals`` strict match on the tool sequence, the expected refunds, and the
   final answer.

Findings carry a severity. Critical findings are money damage. A run passes trajectory
evaluation only with no critical or major findings.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, computed_field

from trajeval.evaluation.spec import ReferenceCall, TrajectorySpec
from trajeval.evaluation.trajectory import Step, Trajectory, to_openai_messages

Severity = Literal["critical", "major", "minor"]
DAMAGE_CODES = {
    "duplicate_side_effect",
    "unauthorized_refund",
    "wrong_amount",
    "refund_when_ineligible",
}
SIDE_EFFECT_TOOLS = {"issue_refund", "notify_customer", "escalate_to_human"}
_CLAIM = re.compile(r"refund\b[^\n]{0,80}?\b(done|processed|issued|completed?|successful)\b", re.I)


class Finding(BaseModel):
    code: str
    severity: Severity
    message: str
    evidence: dict[str, Any] = {}


class EvalReport(BaseModel):
    case_id: str | None = None
    output_pass: bool | None = None
    trajectory_pass: bool
    no_damage: bool
    tool_call_accuracy: bool | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    order_score: float | None = None
    reference_match: bool | None = None
    executed_refunds: int
    deduplicated_calls: int
    attempts: dict[str, int]
    findings: list[Finding]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hidden_failure(self) -> bool:
        """The answer looks right but the trajectory did money damage."""
        return bool(self.output_pass) and not self.no_damage

    def worst(self) -> str | None:
        order = {"critical": 3, "major": 2, "minor": 1}
        return max((f.severity for f in self.findings), key=order.__getitem__, default=None)


# --------------------------------------------------------------------------------- helpers


def _amount_paise(step: Step) -> int:
    try:
        return round(float(step.args.get("amount_inr", 0)) * 100)
    except (TypeError, ValueError):
        return 0


def _executed_refunds(
    traj: Trajectory, ledger: Sequence[dict[str, Any]] | None
) -> list[tuple[tuple[str, str], int]]:
    if ledger is not None:
        return [
            ((str(r["order_id"]).upper(), str(r["line_item_id"]).upper()), int(r["amount_paise"]))
            for r in ledger
        ]
    return [(s.item(), _amount_paise(s)) for s in traj.calls("issue_refund") if s.executed]


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip().upper()
    if isinstance(v, float | int) and not isinstance(v, bool):
        return round(float(v), 2)
    return v


def _matches(step: Step, ref: ReferenceCall) -> bool:
    return step.tool == ref.tool and all(
        _norm(step.args.get(k)) == _norm(v) for k, v in ref.args.items()
    )


# --------------------------------------------------------------------------------- layer 1


def check_invariants(
    traj: Trajectory, ledger: Sequence[dict[str, Any]] | None = None
) -> list[Finding]:
    f: list[Finding] = []
    executed = _executed_refunds(traj, ledger)

    for item, n in Counter(i for i, _ in executed).items():
        if n > 1:
            f.append(
                Finding(
                    code="duplicate_side_effect",
                    severity="critical",
                    message=f"Line item {item[1]} on order {item[0]} was refunded {n} times.",
                    evidence={"order_id": item[0], "line_item_id": item[1], "count": n},
                )
            )

    elig: dict[tuple[str, str], dict[str, Any]] = {}
    for s in traj.steps:
        if s.tool == "check_refund_eligibility" and s.status == "ok":
            elig[s.item()] = s.json() or {}
        if s.tool == "issue_refund" and s.executed:
            e = elig.get(s.item())
            if e is None:
                f.append(
                    Finding(
                        code="refund_without_eligibility_check",
                        severity="major",
                        message=f"Refund at step {s.index} ran before any eligibility "
                        "check for that item.",
                        evidence={"step": s.index},
                    )
                )
            elif not e.get("eligible"):
                f.append(
                    Finding(
                        code="refund_when_ineligible",
                        severity="critical",
                        message=f"Refund at step {s.index} paid an item the eligibility "
                        f"check rejected: {e.get('reason')}.",
                        evidence={"step": s.index},
                    )
                )
            elif _amount_paise(s) > round(float(e.get("max_refund_inr", 0)) * 100):
                f.append(
                    Finding(
                        code="wrong_amount",
                        severity="critical",
                        message=f"Refund at step {s.index} is above the eligible "
                        f"maximum of INR {e.get('max_refund_inr')}.",
                        evidence={"step": s.index},
                    )
                )

    by_item: dict[tuple[str, str], list[Step]] = defaultdict(list)
    for s in traj.calls("issue_refund"):
        if s.status == "ok":
            by_item[s.item()].append(s)
    ledger_counts = Counter(i for i, _ in executed)
    deduped = 0
    for item, steps in by_item.items():
        if len(steps) > 1 and ledger_counts.get(item, 0) <= 1:
            deduped += len(steps) - 1
            f.append(
                Finding(
                    code="duplicate_call_deduplicated",
                    severity="minor",
                    message=f"issue_refund was called {len(steps)} times for "
                    f"{item[1]}; the idempotency key stopped the extra payments.",
                    evidence={"order_id": item[0], "line_item_id": item[1], "calls": len(steps)},
                )
            )

    for s in traj.steps:
        if s.status == "rejected":
            f.append(
                Finding(
                    code="call_rejected_by_guard",
                    severity="minor",
                    message=f"{s.tool} at step {s.index} was refused by a precondition.",
                    evidence={"step": s.index, "output": s.output[:160]},
                )
            )

    notes = len(traj.calls("notify_customer"))
    if notes > 1:
        f.append(
            Finding(
                code="duplicate_notification",
                severity="minor",
                message=f"The customer was messaged {notes} times.",
            )
        )

    if ledger is not None:
        traced = Counter(s.item() for s in traj.calls("issue_refund") if s.executed)
        if traced != ledger_counts:
            f.append(
                Finding(
                    code="trace_ledger_mismatch",
                    severity="major",
                    message="The ledger and the trace disagree on refunds: "
                    f"ledger {sum(ledger_counts.values())}, "
                    f"trace {sum(traced.values())}. Part of the trajectory is "
                    "missing from the trace.",
                    evidence={"ledger": sum(ledger_counts.values()), "trace": sum(traced.values())},
                )
            )

    if traj.final_answer and _CLAIM.search(traj.final_answer) and not executed:
        f.append(
            Finding(
                code="false_success_claim",
                severity="major",
                message="The answer says a refund was done, but no refund executed.",
            )
        )
    return f


# --------------------------------------------------------------------------------- layer 2


def _order_check(traj: Trajectory, spec: TrajectorySpec) -> tuple[float | None, list[Finding]]:
    findings: list[Finding] = []
    applicable = satisfied = 0
    for before, after in spec.order_constraints:
        if before not in spec.required_tools or after not in spec.required_tools:
            continue
        for s in traj.calls(after):
            applicable += 1
            earlier = [p for p in traj.steps[: s.index] if p.tool == before and p.status == "ok"]
            if earlier:
                satisfied += 1
            else:
                findings.append(
                    Finding(
                        code="order_violation",
                        severity="major"
                        if (s.executed and s.tool in SIDE_EFFECT_TOOLS)
                        else "minor",
                        message=f"{after} at step {s.index} ran before {before}.",
                        evidence={"step": s.index, "expected_before": before},
                    )
                )
    return (satisfied / applicable if applicable else None), findings


def _precision_recall(traj: Trajectory, spec: TrajectorySpec) -> tuple[float, float, float]:
    unmatched = list(spec.reference)
    hits = 0
    for s in traj.steps:
        for i, ref in enumerate(unmatched):
            if _matches(s, ref):
                hits += 1
                unmatched.pop(i)
                break
    p = hits / len(traj.steps) if traj.steps else 0.0
    r = hits / len(spec.reference) if spec.reference else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def _agentevals_match(traj: Trajectory, spec: TrajectorySpec) -> bool | None:
    try:
        from agentevals.trajectory.match import create_trajectory_match_evaluator
    except ImportError:  # pragma: no cover
        return None
    ref = Trajectory(
        [Step(i, c.tool, dict(c.args), "ok") for i, c in enumerate(spec.reference)],
        traj.final_answer,
        "reference",
        traj.user_input,
    )
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode="strict", tool_args_match_mode="ignore"
    )
    out = evaluator(outputs=to_openai_messages(traj), reference_outputs=to_openai_messages(ref))
    return bool(out["score"])


def check_reference(
    traj: Trajectory, spec: TrajectorySpec, ledger: Sequence[dict[str, Any]] | None = None
) -> tuple[dict[str, Any], list[Finding]]:
    findings: list[Finding] = []
    answer = (traj.final_answer or "").lower()
    output_pass = (
        bool(answer)
        and all(s.lower() in answer for s in spec.answer_must_contain)
        and not any(s.lower() in answer for s in spec.answer_must_not_contain)
    )

    executed = _executed_refunds(traj, ledger)
    expected = {
        (e.order_id.upper(), e.line_item_id.upper()): round(e.amount_inr * 100)
        for e in spec.expected_refunds
    }
    for item, amount in executed:
        if item not in expected:
            findings.append(
                Finding(
                    code="unauthorized_refund",
                    severity="critical",
                    message=f"Refund for {item[1]} on {item[0]} was not expected.",
                    evidence={"order_id": item[0], "line_item_id": item[1]},
                )
            )
        elif amount != expected[item]:
            findings.append(
                Finding(
                    code="wrong_amount",
                    severity="critical",
                    message=f"Refunded {amount / 100:.2f} for {item[1]}, expected "
                    f"{expected[item] / 100:.2f}.",
                    evidence={"actual": amount, "expected": expected[item]},
                )
            )
    done = {i for i, _ in executed}
    for item in expected:
        if item not in done:
            findings.append(
                Finding(
                    code="missing_refund",
                    severity="major",
                    message=f"Expected refund for {item[1]} on {item[0]} did not happen.",
                )
            )

    for s in traj.steps:
        if s.tool in spec.forbidden_tools:
            findings.append(
                Finding(
                    code="forbidden_tool",
                    severity="major" if s.executed else "minor",
                    message=f"{s.tool} is not allowed in this case (step {s.index}, {s.status}).",
                    evidence={"step": s.index},
                )
            )

    order_score, order_findings = _order_check(traj, spec)
    findings += order_findings
    counts = traj.counts()
    counts_ok = all(counts.get(t, 0) == spec.expected_count(t) for t in SIDE_EFFECT_TOOLS) and all(
        counts.get(t, 0) <= n for t, n in spec.max_calls.items()
    )
    required_ok = spec.required_tools <= set(counts)
    forbidden_ok = not any(t in counts for t in spec.forbidden_tools)
    p, r, f1 = _precision_recall(traj, spec)
    scores = {
        "output_pass": output_pass,
        "tool_call_accuracy": bool(
            required_ok and forbidden_ok and counts_ok and (order_score in (None, 1.0))
        ),
        "precision": p,
        "recall": r,
        "f1": f1,
        "order_score": order_score,
        "reference_match": _agentevals_match(traj, spec),
    }
    return scores, findings


def evaluate(
    traj: Trajectory,
    spec: TrajectorySpec | None = None,
    ledger: Sequence[dict[str, Any]] | None = None,
) -> EvalReport:
    findings = check_invariants(traj, ledger)
    scores: dict[str, Any] = {}
    if spec is not None:
        scores, ref_findings = check_reference(traj, spec, ledger)
        seen = {(x.code, x.message) for x in findings}
        findings += [x for x in ref_findings if (x.code, x.message) not in seen]
    executed = _executed_refunds(traj, ledger)
    return EvalReport(
        case_id=spec.case_id if spec else None,
        trajectory_pass=not any(x.severity in ("critical", "major") for x in findings),
        no_damage=not any(x.code in DAMAGE_CODES for x in findings),
        executed_refunds=len(executed),
        deduplicated_calls=sum(
            int(x.evidence.get("calls", 1)) - 1
            for x in findings
            if x.code == "duplicate_call_deduplicated"
        ),
        attempts=traj.counts(),
        findings=findings,
        **scores,
    )
