"""Prometheus metrics for the agent service (online trajectory evaluation)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram

from trajeval.evaluation.evaluator import EvalReport
from trajeval.evaluation.trajectory import Trajectory

REGISTRY = CollectorRegistry()

RUNS = Counter("trajeval_runs_total", "Agent runs by final status", ["status"], registry=REGISTRY)
EVALUATIONS = Counter(
    "trajeval_evaluations_total", "Trajectory evaluations", ["source"], registry=REGISTRY
)
FINDINGS = Counter(
    "trajeval_findings_total", "Evaluation findings", ["code", "severity"], registry=REGISTRY
)
DAMAGE = Counter(
    "trajeval_damaging_runs_total", "Runs with money damage (critical findings)", registry=REGISTRY
)
TRAJECTORY_FAIL = Counter(
    "trajeval_trajectory_failures_total", "Runs failing trajectory evaluation", registry=REGISTRY
)
TOOL_CALLS = Counter(
    "trajeval_tool_calls_total", "Tool calls", ["tool", "status"], registry=REGISTRY
)
REPLAYS = Counter(
    "trajeval_idempotent_replays_total",
    "Side-effect calls answered by an idempotency key instead of moving money",
    registry=REGISTRY,
)
HTTP_LATENCY = Histogram(
    "trajeval_http_request_seconds",
    "HTTP latency",
    ["method", "route", "status"],
    registry=REGISTRY,
)


def record_evaluation(report: EvalReport, traj: Trajectory | None, source: str) -> None:
    EVALUATIONS.labels(source).inc()
    for f in report.findings:
        FINDINGS.labels(f.code, f.severity).inc()
    if not report.no_damage:
        DAMAGE.inc()
    if not report.trajectory_pass:
        TRAJECTORY_FAIL.inc()
    if traj is not None:
        for s in traj.steps:
            TOOL_CALLS.labels(s.tool, s.status).inc()
            if s.replayed:
                REPLAYS.inc()
