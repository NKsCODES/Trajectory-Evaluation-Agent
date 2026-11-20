"""Mock payment provider (Stripe-style) as its own FastAPI service.

POST /v1/refunds             create a refund; honours the ``Idempotency-Key`` header
GET  /v1/refunds             list refunds by order_id or case_id (settle=true settles pending)
GET  /v1/charges/{order_id}  charge details
POST /v1/admin/seed          load the demo charges (dev only)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, generate_latest
from pydantic import BaseModel, Field

from trajeval import __version__
from trajeval.payments.ledger import PaymentError, PaymentLedger

REGISTRY = CollectorRegistry()
REFUNDS = Counter("payments_refunds_created_total", "Refunds created", registry=REGISTRY)
REPLAYS = Counter(
    "payments_idempotent_replays_total",
    "Requests answered from a stored idempotent response",
    registry=REGISTRY,
)
ERRORS = Counter("payments_errors_total", "Rejected requests", ["code"], registry=REGISTRY)


class RefundRequest(BaseModel):
    order_id: str = Field(..., max_length=32)
    line_item_id: str = Field(..., max_length=32)
    amount_paise: int = Field(..., gt=0, le=100_000_000)
    reason: str = Field("", max_length=500)
    metadata: dict[str, str | None] = {}


def create_payments_app(ledger: PaymentLedger | None = None, db_url: str = "sqlite://") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ledger = ledger or PaymentLedger(db_url)
        yield

    app = FastAPI(title="Mock payment provider", version=__version__, lifespan=lifespan)

    @app.exception_handler(PaymentError)
    async def payment_error(_: Request, exc: PaymentError) -> JSONResponse:
        ERRORS.labels(exc.code).inc()
        return JSONResponse(
            {"error": {"code": exc.code, "message": exc.message}}, status_code=exc.http_status
        )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/refunds")
    def create_refund(
        body: RefundRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, max_length=80),
    ) -> JSONResponse:
        led: PaymentLedger = request.app.state.ledger
        res = led.create_refund(
            order_id=body.order_id,
            line_item_id=body.line_item_id,
            amount_paise=body.amount_paise,
            reason=body.reason,
            case_id=body.metadata.get("case_id"),
            idempotency_key=idempotency_key,
        )
        (REPLAYS if res.replayed else REFUNDS).inc()
        headers = {"Idempotent-Replayed": "true"} if res.replayed else {}
        return JSONResponse(res.refund, headers=headers)

    @app.get("/v1/refunds")
    def list_refunds(
        request: Request,
        order_id: str | None = Query(None),
        case_id: str | None = Query(None),
        settle: bool = False,
    ) -> dict[str, Any]:
        led: PaymentLedger = request.app.state.ledger
        return {"data": led.list_refunds(order_id=order_id, case_id=case_id, settle=settle)}

    @app.get("/v1/charges/{order_id}")
    def get_charge(order_id: str, request: Request) -> dict[str, Any]:
        return dict(request.app.state.ledger.get_charge(order_id))

    @app.post("/v1/admin/seed")
    def seed(request: Request) -> dict[str, int]:
        from trajeval.agent.store_data import seed_ledger

        return {"charges": seed_ledger(request.app.state.ledger)}

    return app


def app_factory() -> FastAPI:
    """Entry point for uvicorn. Seeds the demo charges when PAYMENTS_SEED_DEMO=true."""
    import os

    ledger = PaymentLedger(os.getenv("PAYMENTS_DATABASE_URL", "sqlite:///./data/ledger.db"))
    if os.getenv("PAYMENTS_SEED_DEMO", "true").lower() == "true":
        from trajeval.agent.store_data import seed_ledger

        seed_ledger(ledger)
    return create_payments_app(ledger)
