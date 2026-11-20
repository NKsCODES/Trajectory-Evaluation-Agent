"""PostgreSQL advisory locks for schema setup across replicas, without deadlocks.

Replicas that boot together must not run DDL at the same time, so setup runs under an advisory
lock. The obvious way, ``SELECT pg_advisory_lock(k)``, deadlocks here: a session blocked in it
sits inside an open transaction, and LangGraph's Postgres checkpointer migrations run
``CREATE INDEX CONCURRENTLY``, which waits for every open transaction to finish. The lock holder
waits for its index, the index waits for the waiter, the waiter waits for the lock holder.
PostgreSQL cannot detect that cycle, so every pod hangs at startup.

Polling ``pg_try_advisory_lock`` and ending the transaction between attempts keeps waiters out
of any transaction, which breaks the cycle.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

POLL_S = 0.2
TIMEOUT_S = 120.0


def _wait(try_lock: Callable[[], bool], end_txn: Callable[[], None]) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        got = try_lock()
        end_txn()
        if got:
            return
        if time.monotonic() > deadline:
            raise TimeoutError("timed out waiting for the schema setup lock")
        time.sleep(POLL_S)


@contextmanager
def sqlalchemy_lock(engine: Engine, key: int) -> Iterator[Connection]:
    with engine.connect() as conn:
        _wait(
            lambda: bool(
                conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key}).scalar()
            ),
            conn.commit,
        )
        try:
            yield conn
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
            conn.commit()


@contextmanager
def psycopg_lock(conn: Any, key: int) -> Iterator[None]:
    """For an autocommit psycopg connection (as used by the LangGraph checkpointer pool)."""
    _wait(
        lambda: bool(conn.execute("SELECT pg_try_advisory_lock(%s)", (key,)).fetchone()[0]),
        lambda: None,
    )
    try:
        yield
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (key,))
