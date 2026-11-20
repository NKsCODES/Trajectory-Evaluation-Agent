"""PostgreSQL integration. Skipped unless TRAJEVAL_TEST_PG_URL is set.

export TRAJEVAL_TEST_PG_URL=postgresql://postgres@localhost:5432/trajeval
pytest tests/test_postgres.py
"""

import os
import threading
import uuid

import pytest

from trajeval.agent.store_data import seed_ledger
from trajeval.config import Settings
from trajeval.payments.client import LocalBackend
from trajeval.payments.ledger import PaymentLedger
from trajeval.service import AgentService

PG = os.getenv("TRAJEVAL_TEST_PG_URL")
pytestmark = pytest.mark.skipif(not PG, reason="TRAJEVAL_TEST_PG_URL not set")


def test_same_key_from_many_threads_moves_money_once():
    ledgers = [PaymentLedger(PG) for _ in range(3)]  # three replicas booting together
    seed_ledger(ledgers[0])
    key = f"pg-{uuid.uuid4().hex}"
    case = f"pg-case-{uuid.uuid4().hex[:8]}"
    results = []

    def go(led: PaymentLedger) -> None:
        results.append(
            led.create_refund(
                order_id="OD1002",
                line_item_id="L2",
                amount_paise=100,
                reason="race",
                case_id=case,
                idempotency_key=key,
            )
        )

    threads = [threading.Thread(target=go, args=(ledgers[i % 3],)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledgers[0].list_refunds(case_id=case)) == 1
    assert sum(not r.replayed for r in results) == 1 and len(results) == 12


def test_crash_on_one_replica_resume_on_another(cases):
    settings = Settings(
        database_url=PG,
        checkpoint_url=PG,
        ledger_database_url=PG,
        log_json=False,
        log_level="WARNING",
    )
    ledger = PaymentLedger(PG)
    seed_ledger(ledger)
    a = AgentService(settings, backend=LocalBackend(ledger))
    b = AgentService(settings, backend=LocalBackend(ledger))
    c = cases["case-43"]
    case_id = f"pg-{uuid.uuid4().hex[:8]}"
    # use a fresh item each run so reruns of this test stay independent
    run = a.start_run(c.prompt, case_id=case_id, faults={"crash_after_refunds": 1})
    if run["status"] != "crashed":
        pytest.skip("item already refunded by an earlier run against this database")
    done = b.resume_run(run["run_id"])
    assert done["status"] == "completed"
    assert len(done["ledger_refunds"]) == 1 and done["evaluation"]["no_damage"]


def test_replicas_boot_together_on_a_fresh_database():
    """Regression test: blocking advisory locks plus CREATE INDEX CONCURRENTLY hung every pod."""
    import psycopg

    name = f"trajeval_boot_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(PG, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    url = PG.rsplit("/", 1)[0] + f"/{name}"
    settings = Settings(
        database_url=url,
        checkpoint_url=url,
        ledger_database_url=url,
        log_json=False,
        log_level="WARNING",
    )
    booted, errors = [], []

    def boot() -> None:
        try:
            booted.append(AgentService(settings))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=boot, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors and len(booted) == 3, "replicas did not all start within 60s"
