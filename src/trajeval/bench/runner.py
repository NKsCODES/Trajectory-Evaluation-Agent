"""Benchmark harness.

Runs the 50 cases under three variants of the same agent:

``naive``       no idempotency keys, no preconditions (a typical first version).
``idempotent``  idempotency keys on every refund, safe client retries.
``hardened``    keys plus a precondition guard: no refund without a passing eligibility check.

Each run is graded four ways, to show what each evaluation layer can and cannot see:

1. **Output only**: does the final answer say the right thing?
2. **Graph trace**: trajectory from the agent's own message history, no ledger.
3. **Execution log**: trajectory from the tool execution log, no ledger.
4. **Full**: execution log reconciled with the payment ledger. This is the ground truth for
   money damage, because the ledger is the system of record.
"""

from __future__ import annotations

import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from trajeval.agent.context import InMemoryLog, RunContext, SimulatedCrash
from trajeval.agent.graph import build_agent_graph
from trajeval.agent.store_data import OrderStore, seed_ledger
from trajeval.agent.tools import default_tools
from trajeval.bench.scenarios import Case, benchmark_cases
from trajeval.config import SafetyConfig
from trajeval.evaluation.evaluator import DAMAGE_CODES, evaluate
from trajeval.evaluation.trajectory import from_execution_log, from_messages
from trajeval.payments.client import FaultPlan, FaultyBackend, LocalBackend, PaymentClient
from trajeval.payments.ledger import PaymentLedger

VARIANTS: dict[str, SafetyConfig] = {
    "naive": SafetyConfig(idempotency_keys=False, preconditions=False),
    "idempotent": SafetyConfig(idempotency_keys=True, preconditions=False),
    "hardened": SafetyConfig(idempotency_keys=True, preconditions=True),
}
MAX_RESUMES = 3


@dataclass
class CaseResult:
    case_id: str
    category: str
    variant: str
    final_answer: str | None
    output_pass: bool
    trajectory_pass: bool
    damage: bool
    damage_codes: list[str]
    detected_by_graph_trace: bool
    detected_by_execution_log: bool
    tool_call_accuracy: bool
    f1: float
    reference_match: bool | None
    executed_refunds: int
    expected_refunds: int
    excess_refunds: int
    excess_paise: int
    deduplicated_calls: int
    attempts: dict[str, int]
    findings: list[dict[str, Any]]
    crashes: int
    seconds: float

    @property
    def hidden_failure(self) -> bool:
        return self.output_pass and self.damage

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hidden_failure"] = self.hidden_failure
        return d


def run_case(
    case: Case, variant: str, safety: SafetyConfig, model: BaseChatModel, ledger: PaymentLedger
) -> CaseResult:
    t0 = time.perf_counter()
    backend = FaultyBackend(LocalBackend(ledger), FaultPlan(case.timeouts_after_commit))
    client = PaymentClient(
        backend, idempotency_keys=safety.idempotency_keys, retries=safety.client_retries
    )
    run_id = f"{variant}:{case.id}"
    ctx = RunContext(
        run_id=run_id,
        case_id=case.id,
        payments=client,
        orders=OrderStore(),
        safety=safety,
        log=InMemoryLog(),
        crash_after_refunds=case.crash_after_refunds,
    )
    graph = build_agent_graph(
        model, default_tools(), context_for=lambda _: ctx, checkpointer=InMemorySaver()
    )
    config = cast(RunnableConfig, {"configurable": {"thread_id": run_id}, "recursion_limit": 60})
    payload: Any = {"messages": [HumanMessage(content=case.prompt)]}
    crashes = 0
    while True:
        try:
            graph.invoke(payload, config)
            break
        except SimulatedCrash:
            crashes += 1
            if crashes > MAX_RESUMES:
                raise
            payload = None  # resume from the last checkpoint, as a restarted pod would

    messages = graph.get_state(config).values["messages"]
    final = from_messages(messages).final_answer
    ledger_rows = ledger.list_refunds(case_id=case.id)

    full = evaluate(
        from_execution_log(ctx.log.events(), final, case.prompt), case.spec, ledger_rows
    )
    graph_only = evaluate(from_messages(messages), case.spec, None)
    log_only = evaluate(from_execution_log(ctx.log.events(), final, case.prompt), case.spec, None)

    expected = {
        (e.order_id, e.line_item_id): round(e.amount_inr * 100) for e in case.spec.expected_refunds
    }
    excess = len(ledger_rows) - len(expected)
    excess_paise = sum(int(r["amount_paise"]) for r in ledger_rows) - sum(expected.values())
    damage_codes = sorted({f.code for f in full.findings if f.code in DAMAGE_CODES})
    return CaseResult(
        case_id=case.id,
        category=case.category,
        variant=variant,
        final_answer=final,
        output_pass=bool(full.output_pass),
        trajectory_pass=full.trajectory_pass,
        damage=not full.no_damage,
        damage_codes=damage_codes,
        detected_by_graph_trace=not graph_only.no_damage,
        detected_by_execution_log=not log_only.no_damage,
        tool_call_accuracy=bool(full.tool_call_accuracy),
        f1=float(full.f1 or 0.0),
        reference_match=full.reference_match,
        executed_refunds=len(ledger_rows),
        expected_refunds=len(expected),
        excess_refunds=max(0, excess),
        excess_paise=max(0, excess_paise),
        deduplicated_calls=full.deduplicated_calls,
        attempts=full.attempts,
        findings=[f.model_dump() for f in full.findings],
        crashes=crashes,
        seconds=round(time.perf_counter() - t0, 4),
    )


def run_variant(
    variant: str, safety: SafetyConfig, model: BaseChatModel, cases: Sequence[Case]
) -> list[CaseResult]:
    ledger = PaymentLedger("sqlite://")
    seed_ledger(ledger)
    return [run_case(c, variant, safety, model, ledger) for c in cases]


def summarize(results: Sequence[CaseResult]) -> dict[str, Any]:
    n = len(results)
    damage = [r for r in results if r.damage]
    pct = (lambda k: round(k / n, 4)) if n else (lambda k: 0.0)
    return {
        "variant": results[0].variant if results else "",
        "cases": n,
        "output_pass": sum(r.output_pass for r in results),
        "trajectory_pass": sum(r.trajectory_pass for r in results),
        "damage_runs": len(damage),
        "damage_rate": pct(len(damage)),
        "hidden_failures": sum(r.hidden_failure for r in results),
        "hidden_failure_rate": pct(sum(r.hidden_failure for r in results)),
        "extra_refunds": sum(r.excess_refunds for r in results),
        "extra_inr": round(sum(r.excess_paise for r in results) / 100, 2),
        "tool_call_accuracy": sum(r.tool_call_accuracy for r in results),
        "tool_call_accuracy_rate": pct(sum(r.tool_call_accuracy for r in results)),
        "mean_f1": round(statistics.mean(r.f1 for r in results), 4) if n else 0.0,
        "reference_match": sum(bool(r.reference_match) for r in results),
        "deduplicated_calls": sum(r.deduplicated_calls for r in results),
        "detected_output_only": sum(1 for r in damage if not r.output_pass),
        "detected_graph_trace": sum(1 for r in damage if r.detected_by_graph_trace),
        "detected_execution_log": sum(1 for r in damage if r.detected_by_execution_log),
        "detected_full": len(damage),
        "finding_codes": dict(Counter(f["code"] for r in results for f in r.findings)),
    }


def by_category(results: Sequence[CaseResult]) -> list[dict[str, Any]]:
    rows = []
    for cat in dict.fromkeys(r.category for r in results):
        rs = [r for r in results if r.category == cat]
        rows.append(
            {
                "category": cat,
                "cases": len(rs),
                "output_pass": sum(r.output_pass for r in rs),
                "damage_runs": sum(r.damage for r in rs),
                "hidden_failures": sum(r.hidden_failure for r in rs),
                "tool_call_accuracy": sum(r.tool_call_accuracy for r in rs),
                "extra_refunds": sum(r.excess_refunds for r in rs),
                "deduplicated_calls": sum(r.deduplicated_calls for r in rs),
            }
        )
    return rows


def run_benchmark(
    model: BaseChatModel,
    variants: dict[str, SafetyConfig] | None = None,
    cases: Sequence[Case] | None = None,
) -> dict[str, Any]:
    cases = list(cases or benchmark_cases())
    out: dict[str, Any] = {"variants": {}, "results": []}
    for name, safety in (variants or VARIANTS).items():
        results = run_variant(name, safety, model, cases)
        out["variants"][name] = {
            "summary": summarize(results),
            "by_category": by_category(results),
            "safety": safety.model_dump(),
        }
        out["results"].extend(r.to_dict() for r in results)
    return out
