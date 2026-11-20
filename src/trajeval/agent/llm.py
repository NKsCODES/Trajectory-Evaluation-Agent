"""Chat model factory. Provider SDKs are optional extras, imported only when selected."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel

from trajeval.config import Settings


def build_chat_model(settings: Settings, resolver: Any = None) -> BaseChatModel:
    if settings.llm_provider == "fake":
        from trajeval.agent.fake_llm import ScriptedChatModel
        from trajeval.bench.scenarios import default_resolver

        return ScriptedChatModel(resolver=resolver or default_resolver())
    if not settings.llm_model:
        raise ValueError("TRAJEVAL_LLM_MODEL is required for real providers.")
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_completion_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_s,
            base_url=settings.llm_base_url,
            max_retries=2,
        )
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(  # type: ignore[call-arg]
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_s,
            max_retries=2,
        )
    raise ValueError(f"unknown provider {settings.llm_provider!r}")
