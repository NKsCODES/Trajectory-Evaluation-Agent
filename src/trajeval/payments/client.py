"""Payment client used by the agent's tools.

Ports and adapters: the agent talks to a ``PaymentBackend``. ``LocalBackend`` calls the ledger
in-process (tests, benchmark); ``HttpBackend`` calls the payment service over HTTP (production).
``FaultyBackend`` wraps either one to inject the failure that causes double refunds in real
systems: the provider commits the refund, then the response is lost.

``PaymentClient`` owns the retry policy. It retries a timed-out refund only when it has an
idempotency key, because retrying a non-idempotent POST is exactly how money moves twice.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_none

from trajeval.payments.ledger import (
    GatewayTimeout,
    IdempotencyMismatch,
    PaymentError,
    PaymentLedger,
    RefundExceedsCharge,
)


def refund_idempotency_key(case_id: str, order_id: str, line_item_id: str) -> str:
    """Key = the business intent, not the HTTP request.

    One support case refunds one line item at most once, so the key is
    (action, case, order, line item). The amount is left out on purpose: if the agent retries
    with a different amount, the provider rejects the reuse instead of paying again.
    A different item gets a different key, so legitimate multi-item refunds still go through.
    """
    raw = f"refund|{case_id}|{order_id}|{line_item_id}"
    return "idem_" + hashlib.sha256(raw.encode()).hexdigest()[:40]


class PaymentBackend(Protocol):
    def create_refund(
        self,
        *,
        order_id: str,
        line_item_id: str,
        amount_paise: int,
        reason: str,
        case_id: str | None,
        idempotency_key: str | None,
    ) -> dict[str, Any]: ...

    def list_refunds(
        self, *, order_id: str | None = None, case_id: str | None = None, settle: bool = False
    ) -> list[dict[str, Any]]: ...


class LocalBackend:
    def __init__(self, ledger: PaymentLedger) -> None:
        self.ledger = ledger

    def create_refund(self, **kw: Any) -> dict[str, Any]:
        res = self.ledger.create_refund(**kw)
        return {**res.refund, "replayed": res.replayed}

    def list_refunds(self, **kw: Any) -> list[dict[str, Any]]:
        return self.ledger.list_refunds(**kw)


_ERRORS: dict[str, type[PaymentError]] = {
    "idempotency_mismatch": IdempotencyMismatch,
    "amount_exceeds_refundable": RefundExceedsCharge,
}


class HttpBackend:
    def __init__(
        self, base_url: str, timeout_s: float = 10.0, client: httpx.Client | None = None
    ) -> None:
        self.http = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    def create_refund(
        self,
        *,
        order_id: str,
        line_item_id: str,
        amount_paise: int,
        reason: str,
        case_id: str | None,
        idempotency_key: str | None,
    ) -> dict[str, Any]:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        body = {
            "order_id": order_id,
            "line_item_id": line_item_id,
            "amount_paise": amount_paise,
            "reason": reason,
            "metadata": {"case_id": case_id},
        }
        try:
            r = self.http.post("/v1/refunds", json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise GatewayTimeout("payment gateway timed out; refund status unknown") from exc
        if r.status_code >= 400:
            err = r.json().get("error", {})
            raise _ERRORS.get(err.get("code", ""), PaymentError)(err.get("message", r.text))
        return {**r.json(), "replayed": r.headers.get("Idempotent-Replayed") == "true"}

    def list_refunds(
        self, *, order_id: str | None = None, case_id: str | None = None, settle: bool = False
    ) -> list[dict[str, Any]]:
        params = {
            k: v
            for k, v in {
                "order_id": order_id,
                "case_id": case_id,
                "settle": str(settle).lower(),
            }.items()
            if v
        }
        r = self.http.get("/v1/refunds", params=params)
        r.raise_for_status()
        return list(r.json()["data"])


@dataclass
class FaultPlan:
    """Faults to inject into one run."""

    timeouts_after_commit: int = 0  # the next N refunds commit, then the response is lost


class FaultyBackend:
    def __init__(self, inner: PaymentBackend, plan: FaultPlan) -> None:
        self.inner = inner
        self.plan = plan

    def create_refund(self, **kw: Any) -> dict[str, Any]:
        result = self.inner.create_refund(**kw)  # the provider has committed
        if self.plan.timeouts_after_commit > 0 and not result.get("replayed"):
            self.plan.timeouts_after_commit -= 1
            raise GatewayTimeout("payment gateway timed out; refund status unknown")
        return result

    def list_refunds(self, **kw: Any) -> list[dict[str, Any]]:
        return self.inner.list_refunds(**kw)


class PaymentClient:
    def __init__(self, backend: PaymentBackend, idempotency_keys: bool, retries: int = 2) -> None:
        self.backend = backend
        self.idempotency_keys = idempotency_keys
        self.retries = retries
        self.transport_attempts = 0  # requests actually sent, including client retries

    def refund(
        self, *, case_id: str, order_id: str, line_item_id: str, amount_paise: int, reason: str
    ) -> dict[str, Any]:
        key = (
            refund_idempotency_key(case_id, order_id, line_item_id)
            if self.idempotency_keys
            else None
        )
        attempts = self.retries + 1 if key else 1  # never retry a POST without a key
        timed_out = False
        for attempt in Retrying(
            stop=stop_after_attempt(attempts),
            wait=wait_none(),
            retry=retry_if_exception_type(GatewayTimeout),
            reraise=True,
        ):
            with attempt:
                self.transport_attempts += 1
                try:
                    result = self.backend.create_refund(
                        order_id=order_id,
                        line_item_id=line_item_id,
                        amount_paise=amount_paise,
                        reason=reason,
                        case_id=case_id,
                        idempotency_key=key,
                    )
                except GatewayTimeout:
                    timed_out = True
                    raise
                if timed_out and result.get("replayed"):
                    # The first attempt of this same call moved the money; the retry only
                    # fetched its stored response. To the caller this is one executed refund.
                    result = {**result, "replayed": False, "recovered_after_timeout": True}
                return result
        raise AssertionError("unreachable")  # pragma: no cover

    def refunds(
        self, *, order_id: str | None = None, case_id: str | None = None, settle: bool = False
    ) -> list[dict[str, Any]]:
        return self.backend.list_refunds(order_id=order_id, case_id=case_id, settle=settle)
