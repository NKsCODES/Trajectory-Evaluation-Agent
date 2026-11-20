import threading

import pytest
from fastapi.testclient import TestClient

from trajeval.agent.store_data import seed_ledger
from trajeval.payments.api import create_payments_app
from trajeval.payments.client import (
    FaultPlan,
    FaultyBackend,
    HttpBackend,
    LocalBackend,
    PaymentClient,
    refund_idempotency_key,
)
from trajeval.payments.ledger import (
    GatewayTimeout,
    IdempotencyMismatch,
    PaymentLedger,
    RefundExceedsCharge,
)

ORDER, ITEM = "OD1001", "L2"


def _refund(led, key=None, amount=49_900, item=ITEM):
    return led.create_refund(
        order_id=ORDER,
        line_item_id=item,
        amount_paise=amount,
        reason="t",
        case_id="c1",
        idempotency_key=key,
    )


def test_same_key_replays_without_moving_money(ledger):
    a = _refund(ledger, key="k1")
    b = _refund(ledger, key="k1")
    assert not a.replayed and b.replayed
    assert a.refund["refund_id"] == b.refund["refund_id"]
    assert len(ledger.list_refunds(order_id=ORDER)) == 1


def test_no_key_pays_twice(ledger):
    _refund(ledger)
    _refund(ledger)
    assert len(ledger.list_refunds(order_id=ORDER)) == 2


def test_key_reuse_with_other_params_is_rejected(ledger):
    _refund(ledger, key="k2")
    with pytest.raises(IdempotencyMismatch):
        _refund(ledger, key="k2", amount=100)


def test_refund_cap(ledger):
    total = ledger.get_charge(ORDER)["amount_paise"]
    with pytest.raises(RefundExceedsCharge):
        _refund(ledger, amount=total + 1)


def test_concurrent_same_key_moves_money_once(tmp_path):
    led = PaymentLedger(f"sqlite:///{tmp_path}/ledger.db")
    seed_ledger(led)
    results, errors = [], []

    def go():
        try:
            results.append(_refund(led, key="race"))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(led.list_refunds(order_id=ORDER)) == 1
    assert sum(not r.replayed for r in results) == 1


def test_key_is_business_intent():
    k = refund_idempotency_key("case-1", "OD1001", "L1")
    assert k == refund_idempotency_key("case-1", "OD1001", "L1")
    assert k != refund_idempotency_key("case-1", "OD1001", "L2")  # other item: allowed
    assert k != refund_idempotency_key("case-2", "OD1001", "L1")  # other case


def test_client_never_retries_without_key(ledger):
    client = PaymentClient(
        FaultyBackend(LocalBackend(ledger), FaultPlan(1)), idempotency_keys=False
    )
    with pytest.raises(GatewayTimeout):
        client.refund(
            case_id="c", order_id=ORDER, line_item_id=ITEM, amount_paise=49_900, reason="t"
        )
    assert client.transport_attempts == 1
    assert len(ledger.list_refunds(order_id=ORDER)) == 1  # it did go through


def test_client_retries_safely_with_key(ledger):
    client = PaymentClient(FaultyBackend(LocalBackend(ledger), FaultPlan(1)), idempotency_keys=True)
    res = client.refund(
        case_id="c", order_id=ORDER, line_item_id=ITEM, amount_paise=49_900, reason="t"
    )
    assert client.transport_attempts == 2
    assert res["recovered_after_timeout"] and not res["replayed"]
    assert len(ledger.list_refunds(order_id=ORDER)) == 1


def test_http_api_and_backend(ledger):
    app = create_payments_app(ledger)
    with TestClient(app) as http:
        body = {
            "order_id": ORDER,
            "line_item_id": ITEM,
            "amount_paise": 49_900,
            "metadata": {"case_id": "h1"},
        }
        r1 = http.post("/v1/refunds", json=body, headers={"Idempotency-Key": "h-1"})
        r2 = http.post("/v1/refunds", json=body, headers={"Idempotency-Key": "h-1"})
        assert r1.status_code == r2.status_code == 200
        assert "Idempotent-Replayed" not in r1.headers
        assert r2.headers["Idempotent-Replayed"] == "true"
        bad = http.post(
            "/v1/refunds", json={**body, "amount_paise": 1}, headers={"Idempotency-Key": "h-1"}
        )
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "idempotency_mismatch"
        assert http.get("/v1/charges/NOPE").status_code == 404
        assert len(http.get("/v1/refunds", params={"case_id": "h1"}).json()["data"]) == 1

        backend = HttpBackend("http://testserver", client=http)
        out = backend.create_refund(
            order_id=ORDER,
            line_item_id="L3",
            amount_paise=100,
            reason="",
            case_id="h2",
            idempotency_key="h-2",
        )
        again = backend.create_refund(
            order_id=ORDER,
            line_item_id="L3",
            amount_paise=100,
            reason="",
            case_id="h2",
            idempotency_key="h-2",
        )
        assert not out["replayed"] and again["replayed"]
        with pytest.raises(IdempotencyMismatch):
            backend.create_refund(
                order_id=ORDER,
                line_item_id="L3",
                amount_paise=200,
                reason="",
                case_id="h2",
                idempotency_key="h-2",
            )
        assert len(backend.list_refunds(case_id="h2")) == 1
        assert "payments_idempotent_replays_total" in http.get("/metrics").text
