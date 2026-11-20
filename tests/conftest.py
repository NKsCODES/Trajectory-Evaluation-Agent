from __future__ import annotations

import pytest

from trajeval.agent.fake_llm import ScriptedChatModel
from trajeval.agent.store_data import seed_ledger
from trajeval.bench.scenarios import benchmark_cases, default_resolver
from trajeval.config import Settings
from trajeval.payments.ledger import PaymentLedger
from trajeval.service import AgentService


@pytest.fixture
def ledger() -> PaymentLedger:
    led = PaymentLedger("sqlite://")
    seed_ledger(led)
    return led


@pytest.fixture
def model() -> ScriptedChatModel:
    return ScriptedChatModel(resolver=default_resolver())


@pytest.fixture
def cases():
    return {c.id: c for c in benchmark_cases()}


@pytest.fixture
def settings() -> Settings:
    return Settings(
        database_url="sqlite://",
        checkpoint_url="memory",
        ledger_database_url="sqlite://",
        log_json=False,
        log_level="WARNING",
    )


@pytest.fixture
def service(settings: Settings) -> AgentService:
    return AgentService(settings)
