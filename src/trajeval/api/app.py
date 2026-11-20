"""Agent service API.

POST /v1/runs                  run the refund agent on a customer message; returns its trajectory
                               and the trajectory evaluation (invariants, plus spec if given)
POST /v1/runs/{run_id}/resume  resume a run that crashed mid-step
GET  /v1/runs, /v1/runs/{id}   list and inspect runs
POST /v1/evaluate              evaluate any agent's trajectory (OpenAI messages or steps)
GET  /v1/examples              benchmark prompts with their specs, for trying the API
GET  /healthz /readyz /metrics probes and Prometheus
"""

from __future__ import annotations

import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import structlog
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, model_validator

from trajeval import __version__
from trajeval.config import Settings, get_settings
from trajeval.evaluation.evaluator import EvalReport, evaluate
from trajeval.evaluation.spec import TrajectorySpec
from trajeval.evaluation.trajectory import Step, Trajectory, from_messages
from trajeval.logs import configure_logging, get_logger
from trajeval.metrics import HTTP_LATENCY, REGISTRY, record_evaluation
from trajeval.service import AgentService, RunConflict, RunNotFound

log = get_logger(__name__)


class SafetyOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_keys: bool | None = None
    preconditions: bool | None = None
    client_retries: int | None = Field(None, ge=0, le=5)


class Faults(BaseModel):
    """Demo-only fault injection (refused when TRAJEVAL_ENV=prod)."""

    model_config = ConfigDict(extra="forbid")
    timeouts_after_commit: int = Field(0, ge=0, le=3)
    crash_after_refunds: int = Field(0, ge=0, le=3)


class RunCreate(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    case_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    safety: SafetyOverrides | None = None
    spec: TrajectorySpec | None = None
    faults: Faults | None = None


class StepIn(BaseModel):
    tool: str
    args: dict[str, Any] = {}
    status: str = Field("ok", pattern="^(ok|error|rejected)$")
    output: str = ""
    replayed: bool = False


class LedgerRefund(BaseModel):
    order_id: str
    line_item_id: str
    amount_paise: int


class EvaluateRequest(BaseModel):
    messages: list[dict[str, Any]] | None = None
    steps: list[StepIn] | None = None
    final_answer: str | None = None
    spec: TrajectorySpec | None = None
    ledger: list[LedgerRefund] | None = Field(
        None, description="Refunds the system of record shows for this case, if available."
    )

    @model_validator(mode="after")
    def one_source(self) -> EvaluateRequest:
        if (self.messages is None) == (self.steps is None):
            raise ValueError("send exactly one of messages or steps")
        return self


class RunSummary(BaseModel):
    run_id: str
    case_id: str
    message: str
    status: str
    final_answer: str | None
    trajectory_pass: bool | None
    no_damage: bool | None
    created_at: datetime


def create_app(settings: Settings | None = None, service: AgentService | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or AgentService(settings)
        log.info(
            "startup",
            version=__version__,
            provider=settings.llm_provider,
            payments=settings.payments_url,
        )
        yield

    app = FastAPI(
        title="Trajectory Evaluation Agent",
        version=__version__,
        lifespan=lifespan,
        description="Refund agent with idempotent side effects and trajectory evaluation.",
    )

    @app.middleware("http")
    async def context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.bind_contextvars(request_id=rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()
        route = getattr(request.scope.get("route"), "path", "unmatched")
        HTTP_LATENCY.labels(request.method, route, str(response.status_code)).observe(
            time.perf_counter() - start
        )
        response.headers["x-request-id"] = rid
        return response

    def svc(request: Request) -> AgentService:
        return request.app.state.service  # type: ignore[no-any-return]

    def auth(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key and not (
            x_api_key and secrets.compare_digest(x_api_key, settings.api_key)
        ):
            raise HTTPException(401, "invalid or missing X-API-Key")

    @app.exception_handler(RunNotFound)
    async def not_found(_: Request, exc: RunNotFound) -> JSONResponse:
        return JSONResponse({"detail": f"run {exc} not found"}, status_code=404)

    @app.exception_handler(RunConflict)
    async def conflict(_: Request, exc: RunConflict) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"])
    def readyz(service: AgentService = Depends(svc)) -> dict[str, str]:
        try:
            service.store.ping()
            service.backend.list_refunds(case_id="readyz-probe")
        except Exception as exc:
            raise HTTPException(503, f"dependency unavailable: {type(exc).__name__}") from exc
        return {"status": "ready"}

    @app.get("/metrics", tags=["ops"])
    def metrics() -> Response:
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

    v1 = [Depends(auth)]

    @app.post("/v1/runs", status_code=201, dependencies=v1, tags=["runs"])
    def create_run(body: RunCreate, service: AgentService = Depends(svc)) -> dict[str, Any]:
        return service.start_run(
            body.message,
            body.case_id,
            body.safety.model_dump(exclude_none=True) if body.safety else None,
            body.spec.model_dump() if body.spec else None,
            body.faults.model_dump() if body.faults else None,
        )

    @app.post("/v1/runs/{run_id}/resume", dependencies=v1, tags=["runs"])
    def resume(run_id: str, service: AgentService = Depends(svc)) -> dict[str, Any]:
        return service.resume_run(run_id)

    @app.get("/v1/runs", response_model=list[RunSummary], dependencies=v1, tags=["runs"])
    def list_runs(
        status: str | None = Query(None, pattern="^(running|completed|crashed|failed)$"),
        limit: int = Query(50, ge=1, le=500),
        service: AgentService = Depends(svc),
    ) -> list[dict[str, Any]]:
        return service.list_runs(status, limit)

    @app.get("/v1/runs/{run_id}", dependencies=v1, tags=["runs"])
    def get_run(run_id: str, service: AgentService = Depends(svc)) -> dict[str, Any]:
        return service.get_run(run_id)

    @app.post("/v1/evaluate", response_model=EvalReport, dependencies=v1, tags=["evaluation"])
    def evaluate_trajectory(body: EvaluateRequest) -> EvalReport:
        if body.messages is not None:
            traj = from_messages(body.messages)
            if body.final_answer:
                traj.final_answer = body.final_answer
        else:
            traj = Trajectory(
                [
                    Step(i, s.tool, s.args, s.status, s.output, s.replayed)
                    for i, s in enumerate(body.steps or [])
                ],
                body.final_answer,
                "steps",
            )
        ledger = [r.model_dump() for r in body.ledger] if body.ledger is not None else None
        report = evaluate(traj, body.spec, ledger)
        record_evaluation(report, traj, "api")
        return report

    @app.get("/v1/examples", dependencies=v1, tags=["runs"])
    def examples() -> list[dict[str, Any]]:
        from trajeval.bench.scenarios import benchmark_cases

        picks = ("case-01", "case-13", "case-17", "case-23", "case-31", "case-36", "case-41")
        return [
            {
                "case_id": c.id,
                "category": c.category,
                "message": c.prompt,
                "spec": c.spec.model_dump(),
            }
            for c in benchmark_cases()
            if c.id in picks
        ]

    return app


def app_factory() -> FastAPI:
    return create_app()
