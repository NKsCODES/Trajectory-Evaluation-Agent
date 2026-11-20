"""A payment ledger with Stripe-style idempotency keys.

Semantics, modelled on how Stripe documents idempotent requests:

* A request with an ``Idempotency-Key`` that was seen before, with the same parameters, gets
  the stored response back and moves no money. The response is marked ``replayed``.
* The same key with different parameters is an error (``idempotency_mismatch``). That turns a
  silent wrong refund into a loud failure.
* Requests without a key are executed every time. That is the double-refund path.
* The key row and the refund row are written in one database transaction, so a crash can never
  leave "money moved but key not saved" or the reverse.
* Refunds are capped at the amount charged, like real providers. The cap does not stop a
  duplicate partial refund, which is why keys matter.

Amounts are integer paise. Floats never touch money.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    ForeignKey,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    select,
    text,
    update,
)
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

metadata = MetaData()

charges = Table(
    "charges",
    metadata,
    Column("order_id", String(32), primary_key=True),
    Column("amount_paise", BigInteger, nullable=False),
    Column("currency", String(3), nullable=False, default="INR"),
    Column("settlement", String(16), nullable=False, default="instant"),  # instant | async
)

refunds = Table(
    "refunds",
    metadata,
    Column("refund_id", String(40), primary_key=True),
    Column("order_id", String(32), ForeignKey("charges.order_id"), nullable=False, index=True),
    Column("line_item_id", String(32), nullable=False),
    Column("amount_paise", BigInteger, nullable=False),
    Column("reason", Text),
    Column("status", String(16), nullable=False),  # pending | succeeded
    Column("case_id", String(64), index=True),
    Column("idempotency_key", String(80)),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

idempotency_keys = Table(
    "idempotency_keys",
    metadata,
    Column("key", String(80), primary_key=True),
    Column("request_hash", String(64), nullable=False),
    Column("response", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
)

SCHEMA_LOCK_KEY = 8_101_001
KEY_TTL = timedelta(hours=24)


class PaymentError(Exception):
    code = "payment_error"
    http_status = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ChargeNotFound(PaymentError):
    code = "charge_not_found"
    http_status = 404


class RefundExceedsCharge(PaymentError):
    code = "amount_exceeds_refundable"
    http_status = 400


class IdempotencyMismatch(PaymentError):
    code = "idempotency_mismatch"
    http_status = 422


class GatewayTimeout(PaymentError):
    """The request may or may not have been processed. Only safe to retry with a key."""

    code = "gateway_timeout"
    http_status = 504


@dataclass(frozen=True)
class RefundResult:
    refund: dict[str, Any]
    replayed: bool


def _now() -> datetime:
    return datetime.now(UTC)


def request_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        if url in ("sqlite://", "sqlite:///:memory:"):
            return create_engine(
                "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
            )
        path = url.removeprefix("sqlite:///")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10)


def create_schema(engine: Engine) -> None:
    """Create tables; on PostgreSQL under an advisory lock so replicas can boot together."""
    if engine.dialect.name != "postgresql":
        metadata.create_all(engine)
        return
    from trajeval.pglock import sqlalchemy_lock

    with sqlalchemy_lock(engine, SCHEMA_LOCK_KEY) as conn:
        metadata.create_all(conn)
        conn.commit()


def _refund_row(row: Any) -> dict[str, Any]:
    return {
        "refund_id": row.refund_id,
        "order_id": row.order_id,
        "line_item_id": row.line_item_id,
        "amount_paise": int(row.amount_paise),
        "reason": row.reason,
        "status": row.status,
        "case_id": row.case_id,
        "idempotency_key": row.idempotency_key,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


class PaymentLedger:
    def __init__(self, url: str = "sqlite://") -> None:
        self.engine = make_engine(url)
        create_schema(self.engine)

    # ------------------------------------------------------------------ setup

    def ping(self) -> bool:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True

    def upsert_charge(self, order_id: str, amount_paise: int, settlement: str = "instant") -> None:
        with self.engine.begin() as conn:
            exists = conn.execute(
                select(charges.c.order_id).where(charges.c.order_id == order_id)
            ).first()
            if exists:
                conn.execute(
                    update(charges)
                    .where(charges.c.order_id == order_id)
                    .values(amount_paise=amount_paise, settlement=settlement)
                )
            else:
                conn.execute(
                    charges.insert().values(
                        order_id=order_id,
                        amount_paise=amount_paise,
                        currency="INR",
                        settlement=settlement,
                    )
                )

    # ------------------------------------------------------------------ refunds

    def create_refund(
        self,
        *,
        order_id: str,
        line_item_id: str,
        amount_paise: int,
        reason: str = "",
        case_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> RefundResult:
        if amount_paise <= 0:
            raise PaymentError("amount must be positive")
        params = {
            "order_id": order_id,
            "line_item_id": line_item_id,
            "amount_paise": int(amount_paise),
        }
        req_hash = request_hash(params)

        if idempotency_key:
            stored = self._replay(idempotency_key, req_hash)
            if stored is not None:
                return stored
        try:
            with self.engine.begin() as conn:
                if idempotency_key:
                    # Claim the key first. A concurrent request with the same key blocks on the
                    # unique index here until we commit, then fails and replays our response.
                    conn.execute(
                        idempotency_keys.insert().values(
                            key=idempotency_key,
                            request_hash=req_hash,
                            response={},
                            created_at=_now(),
                        )
                    )
                refund = self._insert_refund(conn, params, reason, case_id, idempotency_key)
                if idempotency_key:
                    conn.execute(
                        update(idempotency_keys)
                        .where(idempotency_keys.c.key == idempotency_key)
                        .values(response=refund)
                    )
                return RefundResult(refund=refund, replayed=False)
        except IntegrityError:
            if not idempotency_key:
                raise
            stored = self._replay(idempotency_key, req_hash)
            if stored is None:  # pragma: no cover - the winner rolled back; caller may retry
                raise PaymentError("concurrent request with this key failed; retry") from None
            return stored

    def _replay(self, key: str, req_hash: str) -> RefundResult | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(idempotency_keys).where(idempotency_keys.c.key == key)
            ).first()
        if row is None:
            return None
        if row.request_hash != req_hash:
            raise IdempotencyMismatch(
                "this idempotency key was already used with different parameters"
            )
        return RefundResult(refund=dict(row.response), replayed=True)

    def _insert_refund(
        self,
        conn: Connection,
        params: dict[str, Any],
        reason: str,
        case_id: str | None,
        key: str | None,
    ) -> dict[str, Any]:
        # Lock the charge row so two refunds on one order cannot both pass the cap check.
        charge = conn.execute(
            select(charges).where(charges.c.order_id == params["order_id"]).with_for_update()
        ).first()
        if charge is None:
            raise ChargeNotFound(f"no charge for order {params['order_id']}")
        refunded = conn.execute(
            select(func.coalesce(func.sum(refunds.c.amount_paise), 0)).where(
                refunds.c.order_id == params["order_id"]
            )
        ).scalar_one()
        if int(refunded) + params["amount_paise"] > int(charge.amount_paise):
            raise RefundExceedsCharge(
                f"refund of {params['amount_paise']} paise exceeds the refundable balance "
                f"of {int(charge.amount_paise) - int(refunded)} paise"
            )
        values = {
            "refund_id": "re_" + uuid.uuid4().hex[:20],
            **params,
            "reason": reason,
            "status": "pending" if charge.settlement == "async" else "succeeded",
            "case_id": case_id,
            "idempotency_key": key,
            "created_at": _now(),
        }
        conn.execute(refunds.insert().values(**values))
        values["created_at"] = values["created_at"].isoformat()
        return values

    def list_refunds(
        self, order_id: str | None = None, case_id: str | None = None, settle: bool = False
    ) -> list[dict[str, Any]]:
        """List refunds. ``settle`` marks pending refunds as succeeded, as a status poll would."""
        conds = []
        if order_id:
            conds.append(refunds.c.order_id == order_id)
        if case_id:
            conds.append(refunds.c.case_id == case_id)
        with self.engine.begin() as conn:
            if settle and conds:
                conn.execute(
                    update(refunds)
                    .where(*conds, refunds.c.status == "pending")
                    .values(status="succeeded")
                )
            q = select(refunds).order_by(refunds.c.created_at)
            if conds:
                q = q.where(*conds)
            return [_refund_row(r) for r in conn.execute(q).all()]

    def get_charge(self, order_id: str) -> dict[str, Any]:
        with self.engine.connect() as conn:
            row = conn.execute(select(charges).where(charges.c.order_id == order_id)).first()
        if row is None:
            raise ChargeNotFound(f"no charge for order {order_id}")
        return {
            "order_id": row.order_id,
            "amount_paise": int(row.amount_paise),
            "currency": row.currency,
            "settlement": row.settlement,
        }

    def purge_expired_keys(self, now: datetime | None = None) -> int:
        cutoff = (now or _now()) - KEY_TTL
        with self.engine.begin() as conn:
            res = conn.execute(
                delete(idempotency_keys).where(idempotency_keys.c.created_at < cutoff)
            )
            return int(res.rowcount or 0)
