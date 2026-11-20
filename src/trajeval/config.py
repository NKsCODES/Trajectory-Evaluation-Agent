"""Process configuration from environment variables (prefix ``TRAJEVAL_``)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SafetyConfig(BaseModel):
    """How the agent's side-effecting tools behave. Per run, so the benchmark can compare."""

    idempotency_keys: bool = Field(
        True, description="Send an idempotency key with every refund, derived from business intent."
    )
    preconditions: bool = Field(
        True,
        description="Refuse a refund unless this case already checked eligibility for the item.",
    )
    client_retries: int = Field(
        2, ge=0, le=5, description="Transport retries on timeout. Only used when keys are on."
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRAJEVAL_", env_file=".env", env_nested_delimiter="__", extra="ignore"
    )

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True

    # LLM
    llm_provider: Literal["fake", "openai", "anthropic"] = "fake"
    llm_model: str = ""
    llm_base_url: str | None = None
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 60.0

    # Payment provider: "local" runs the ledger in-process, a URL calls the payment service
    payments_url: str = "local"
    payments_timeout_s: float = 10.0
    ledger_database_url: str = "sqlite:///./data/ledger.db"

    # Agent service persistence
    database_url: str = "sqlite:///./data/agent.db"
    checkpoint_url: str = "sqlite:///./data/checkpoints.db"

    api_key: str | None = None
    safety: SafetyConfig = SafetyConfig()


@lru_cache
def get_settings() -> Settings:
    return Settings()
