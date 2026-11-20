"""Agent service: run the refund agent, persist its execution log, evaluate every trajectory."""

from __future__ import annotations

import os
import sqlite3
import uuid
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from trajeval.agent.context import RunContext, SimulatedCrash
from trajeval.agent.graph import build_agent_graph
from trajeval.agent.llm import build_chat_model
from trajeval.agent.store_data import OrderStore, seed_ledger
from trajeval.agent.tools import default_tools
from trajeval.config import SafetyConfig, Settings
from trajeval.evaluation.evaluator import EvalReport, evaluate
from trajeval.evaluation.spec import TrajectorySpec
from trajeval.evaluation.trajectory import Trajectory, from_execution_log, from_messages
from trajeval.logs import get_logger
from trajeval.metrics import RUNS, record_evaluation
from trajeval.payments.client import (
    FaultPlan,
    FaultyBackend,
    HttpBackend,
    LocalBackend,
    PaymentBackend,
    PaymentClient,
)
from trajeval.payments.ledger import PaymentLedger
from trajeval.pglock import psycopg_lock
from trajeval.store import RunStore, SqlExecutionLog

log = get_logger(__name__)
CHECKPOINT_LOCK_KEY = 8_101_003


class RunNotFound(LookupError):
    pass


class RunConflict(RuntimeError):
    pass


def make_checkpointer(url: str) -> BaseCheckpointSaver[Any]:
    if url == "memory":
        return InMemorySaver()
    if url.startswith("sqlite"):
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = url.removeprefix("sqlite:///")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
        saver.setup()
        return saver
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        url, max_size=10, open=True, kwargs={"autocommit": True, "prepare_threshold": 0}
    )
    pg = PostgresSaver(pool)  # type: ignore[arg-type]
    with pool.connection() as conn, psycopg_lock(conn, CHECKPOINT_LOCK_KEY):
        pg.setup()  # includes CREATE INDEX CONCURRENTLY; see trajeval.pglock
    return pg


class AgentService:
    def __init__(
        self,
        settings: Settings,
        model: BaseChatModel | None = None,
        backend: PaymentBackend | None = None,
        store: RunStore | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or RunStore(settings.database_url)
        self.ledger: PaymentLedger | None = None
        if backend is None:
            if settings.payments_url == "local":
                self.ledger = PaymentLedger(settings.ledger_database_url)
                seed_ledger(self.ledger)
                backend = LocalBackend(self.ledger)
            else:
                backend = HttpBackend(settings.payments_url, settings.payments_timeout_s)
        self.backend = backend
        self.orders = OrderStore()
        self._contexts: dict[str, RunContext] = {}
        self.graph = build_agent_graph(
            model or build_chat_model(settings),
            default_tools(),
            self._context_for,
            checkpointer or make_checkpointer(settings.checkpoint_url),
        )

    # ------------------------------------------------------------------ contexts

    def _make_context(
        self, run_id: str, case_id: str, safety: SafetyConfig, faults: dict[str, int] | None = None
    ) -> RunContext:
        faults = faults or {}
        backend: PaymentBackend = self.backend
        if faults.get("timeouts_after_commit"):
            backend = FaultyBackend(backend, FaultPlan(faults["timeouts_after_commit"]))
        client = PaymentClient(backend, safety.idempotency_keys, safety.client_retries)
        return RunContext(
            run_id=run_id,
            case_id=case_id,
            payments=client,
            orders=self.orders,
            safety=safety,
            log=SqlExecutionLog(self.store, run_id),
            crash_after_refunds=int(faults.get("crash_after_refunds", 0)),
        )

    def _context_for(self, run_id: str) -> RunContext:
        ctx = self._contexts.get(run_id)
        if ctx is None:  # e.g. resumed on another replica: rebuild from the database
            row = self.store.get_run(run_id)
            if row is None:
                raise RunNotFound(run_id)
            ctx = self._make_context(
                run_id, row["case_id"], SafetyConfig.model_validate(row["safety"])
            )
            self._contexts[run_id] = ctx
        return ctx

    @staticmethod
    def _config(run_id: str) -> RunnableConfig:
        return cast(RunnableConfig, {"configurable": {"thread_id": run_id}, "recursion_limit": 60})

    # ------------------------------------------------------------------ runs

    def start_run(
        self,
        message: str,
        case_id: str | None = None,
        safety: dict[str, Any] | None = None,
        spec: dict[str, Any] | None = None,
        faults: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        if faults and self.settings.env == "prod":
            raise RunConflict("fault injection is disabled in prod")
        run_safety = SafetyConfig.model_validate(
            {**self.settings.safety.model_dump(), **(safety or {})}
        )
        run_id = str(uuid.uuid4())
        case_id = case_id or f"case-{run_id[:8]}"
        self.store.create_run(run_id, case_id, message, run_safety.model_dump(), spec)
        self._contexts[run_id] = self._make_context(run_id, case_id, run_safety, faults)
        return self._execute(run_id, {"messages": [HumanMessage(content=message)]})

    def resume_run(self, run_id: str) -> dict[str, Any]:
        if self.store.get_run(run_id) is None:
            raise RunNotFound(run_id)
        if not self.store.claim(run_id, from_status="crashed"):
            raise RunConflict(f"run {run_id} is not crashed")
        return self._execute(run_id, None)

    def _execute(self, run_id: str, payload: Any) -> dict[str, Any]:
        config = self._config(run_id)
        status, error = "completed", None
        try:
            self.graph.invoke(payload, config)
        except SimulatedCrash as exc:
            status, error = "crashed", str(exc)
        except Exception as exc:
            log.exception("run_failed", run_id=run_id)
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        values = self.graph.get_state(config).values or {}
        final = (
            from_messages(values.get("messages", [])).final_answer
            if status == "completed"
            else None
        )
        fields: dict[str, Any] = {"status": status, "final_answer": final, "error": error}
        if status == "completed":
            report, traj = self.evaluate_run(run_id, final)
            record_evaluation(report, traj, "run")
            fields["evaluation"] = report.model_dump()
            self._contexts.pop(run_id, None)
        self.store.update_run(run_id, **fields)
        RUNS.labels(status).inc()
        log.info(
            "run_finished",
            run_id=run_id,
            status=status,
            trajectory_pass=(fields.get("evaluation") or {}).get("trajectory_pass"),
        )
        return self.get_run(run_id)

    def _ledger_for_case(self, case_id: str) -> list[dict[str, Any]]:
        return self.backend.list_refunds(case_id=case_id)

    def evaluate_run(self, run_id: str, final: str | None = None) -> tuple[EvalReport, Trajectory]:
        row = self.store.get_run(run_id)
        if row is None:
            raise RunNotFound(run_id)
        traj = from_execution_log(
            self.store.events(run_id), final or row["final_answer"], row["message"]
        )
        spec = TrajectorySpec.model_validate(row["spec"]) if row.get("spec") else None
        return evaluate(traj, spec, self._ledger_for_case(row["case_id"])), traj

    def get_run(self, run_id: str) -> dict[str, Any]:
        row = self.store.get_run(run_id)
        if row is None:
            raise RunNotFound(run_id)
        events = self.store.events(run_id)
        return {
            **{
                k: row[k]
                for k in (
                    "run_id",
                    "case_id",
                    "message",
                    "status",
                    "final_answer",
                    "safety",
                    "evaluation",
                    "error",
                    "created_at",
                    "updated_at",
                )
            },
            "trajectory": [e.to_dict() for e in events],
            "ledger_refunds": self._ledger_for_case(row["case_id"]),
        }

    def list_runs(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        keep = ("run_id", "case_id", "message", "status", "final_answer", "created_at")
        out = []
        for r in self.store.list_runs(status, limit):
            ev = r.get("evaluation") or {}
            out.append(
                {
                    **{k: r[k] for k in keep},
                    "trajectory_pass": ev.get("trajectory_pass"),
                    "no_damage": ev.get("no_damage"),
                }
            )
        return out
