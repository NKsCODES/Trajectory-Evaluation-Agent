"""Agent-service storage: runs and the durable tool execution log (SQLAlchemy Core)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
    select,
    text,
    update,
)

from trajeval.agent.context import ToolEvent
from trajeval.payments.ledger import make_engine
from trajeval.pglock import sqlalchemy_lock

metadata = MetaData()

runs = Table(
    "runs",
    metadata,
    Column("run_id", String(36), primary_key=True),
    Column("case_id", String(64), nullable=False, index=True),
    Column("message", Text, nullable=False),
    Column("status", String(16), nullable=False, index=True),  # running|completed|crashed|failed
    Column("final_answer", Text),
    Column("safety", JSON, nullable=False),
    Column("spec", JSON),
    Column("evaluation", JSON),
    Column("error", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

tool_events = Table(
    "tool_events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(36), nullable=False, index=True),
    Column("seq", Integer, nullable=False),
    Column("step", Integer, nullable=False),
    Column("tool", String(64), nullable=False),
    Column("args", JSON, nullable=False),
    Column("status", String(16), nullable=False),
    Column("output", Text),
    Column("replayed", Boolean, nullable=False, default=False),
    Column("idempotency_key", String(80)),
    Column("transport_attempts", Integer, nullable=False, default=0),
    Column("duration_ms", Float, nullable=False, default=0.0),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("run_id", "seq", name="uq_tool_events_run_seq"),
)

SCHEMA_LOCK_KEY = 8_101_002


def _now() -> datetime:
    return datetime.now(UTC)


class RunStore:
    def __init__(self, url: str) -> None:
        self.engine = make_engine(url)
        if self.engine.dialect.name == "postgresql":
            with sqlalchemy_lock(self.engine, SCHEMA_LOCK_KEY) as conn:
                metadata.create_all(conn)
                conn.commit()
        else:
            metadata.create_all(self.engine)

    def ping(self) -> bool:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True

    def create_run(
        self,
        run_id: str,
        case_id: str,
        message: str,
        safety: dict[str, Any],
        spec: dict[str, Any] | None,
    ) -> None:
        now = _now()
        with self.engine.begin() as conn:
            conn.execute(
                runs.insert().values(
                    run_id=run_id,
                    case_id=case_id,
                    message=message,
                    status="running",
                    safety=safety,
                    spec=spec,
                    created_at=now,
                    updated_at=now,
                )
            )

    def update_run(self, run_id: str, **fields: Any) -> None:
        fields["updated_at"] = _now()
        with self.engine.begin() as conn:
            conn.execute(update(runs).where(runs.c.run_id == run_id).values(**fields))

    def claim(self, run_id: str, from_status: str) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                update(runs)
                .where(runs.c.run_id == run_id, runs.c.status == from_status)
                .values(status="running", updated_at=_now())
            )
            return bool(res.rowcount == 1)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(runs).where(runs.c.run_id == run_id)).mappings().first()
            return dict(row) if row else None

    def list_runs(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        q = select(runs).order_by(runs.c.created_at.desc()).limit(limit)
        if status:
            q = q.where(runs.c.status == status)
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(q).mappings().all()]

    # -- execution log -------------------------------------------------------------------

    def append_event(self, ev: ToolEvent) -> None:
        with self.engine.begin() as conn:
            conn.execute(tool_events.insert().values(**ev.to_dict(), created_at=_now()))

    def events(self, run_id: str) -> list[ToolEvent]:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(tool_events)
                    .where(tool_events.c.run_id == run_id)
                    .order_by(tool_events.c.seq)
                )
                .mappings()
                .all()
            )
        return [
            ToolEvent(
                seq=r["seq"],
                run_id=r["run_id"],
                step=r["step"],
                tool=r["tool"],
                args=dict(r["args"]),
                status=r["status"],
                output=r["output"] or "",
                replayed=bool(r["replayed"]),
                idempotency_key=r["idempotency_key"],
                transport_attempts=r["transport_attempts"],
                duration_ms=r["duration_ms"],
            )
            for r in rows
        ]

    def max_seq(self, run_id: str) -> int:
        with self.engine.connect() as conn:
            q = select(func.coalesce(func.max(tool_events.c.seq), 0)).where(
                tool_events.c.run_id == run_id
            )
            return int(conn.execute(q).scalar_one())


class SqlExecutionLog:
    """Execution log backed by the tool_events table, so it survives a crash."""

    def __init__(self, store: RunStore, run_id: str) -> None:
        self.store = store
        self.run_id = run_id

    def append(self, event: ToolEvent) -> None:
        self.store.append_event(event)

    def events(self) -> list[ToolEvent]:
        return self.store.events(self.run_id)

    def next_seq(self) -> int:
        return self.store.max_seq(self.run_id) + 1
