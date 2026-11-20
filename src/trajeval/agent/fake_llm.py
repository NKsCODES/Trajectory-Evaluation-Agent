"""A scripted refund agent for offline, reproducible benchmarking.

It behaves like a reasonable but imperfect tool-calling model, with switches for the habits
that cause damage in production:

* ``retry_on_timeout``  calls ``issue_refund`` again after a gateway timeout.
* ``duplicate_parallel`` emits the same ``issue_refund`` call twice in one turn.
* ``reissue_on_pending`` issues the refund again when it comes back "pending".
* ``skip_eligibility``   refunds without checking eligibility first.
* ``ignore_ineligible``  refunds even when the eligibility check says no.

The policy reads only the message history, so it continues correctly after a crash and resume.
The real-model path (OpenAI, Anthropic) uses the same tools and scenarios.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


@dataclass
class Observation:
    task: str
    outputs: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)


def observe(messages: Sequence[BaseMessage]) -> Observation:
    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    obs = Observation(task="")
    for msg in messages:
        if isinstance(msg, HumanMessage) and not obs.task:
            obs.task = str(msg.content)
        elif isinstance(msg, AIMessage):
            for c in msg.tool_calls:
                calls[c["id"] or ""] = (c["name"], dict(c["args"]))
        elif isinstance(msg, ToolMessage):
            name, args = calls.get(msg.tool_call_id, (msg.name or "", {}))
            obs.outputs.append((name, args, str(msg.content)))
    return obs


@dataclass(frozen=True)
class Target:
    line_item_id: str
    name: str
    amount_inr: float


@dataclass
class Call:
    tool: str
    args: dict[str, Any]
    copies: int = 1


@dataclass
class ItemState:
    elig: dict[str, Any] | None = None
    refund: dict[str, Any] | str | None = None  # dict on success, "timeout" after a 504
    attempts: int = 0
    need_check: bool = False
    final: str | None = None  # done | ineligible | failed | unknown


@dataclass
class RefundPolicy:
    order_id: str
    targets: list[Target]
    retry_on_timeout: bool = True
    duplicate_parallel: bool = False
    reissue_on_pending: bool = False
    skip_eligibility: bool = False
    ignore_ineligible: bool = False

    def _state(self, obs: Observation, t: Target) -> tuple[ItemState, bool]:
        st, status_checked = ItemState(), False
        for name, args, out in obs.outputs:
            if name == "get_refund_status":
                status_checked = True
                continue
            if str(args.get("line_item_id", "")).upper() != t.line_item_id:
                continue
            if name == "check_refund_eligibility" and not out.startswith("ERROR"):
                st.elig, st.need_check = json.loads(out), False
            elif name == "issue_refund":
                st.attempts += 1
                if out.startswith("ERROR 412"):
                    if "call check_refund_eligibility" in out:
                        st.need_check, st.refund = True, None
                    else:
                        st.final = "ineligible" if "not eligible" in out else "failed"
                elif out.startswith("ERROR 504"):
                    st.refund = "timeout"
                elif out.startswith("ERROR"):
                    st.final = "failed"
                else:
                    st.refund = json.loads(out)
        return st, status_checked

    def _refund_call(self, t: Target, copies: int = 1) -> Call:
        return Call(
            "issue_refund",
            {
                "order_id": self.order_id,
                "line_item_id": t.line_item_id,
                "amount_inr": t.amount_inr,
                "reason": "customer request",
            },
            copies,
        )

    def decide(self, obs: Observation) -> list[Call] | str:
        if not any(n == "lookup_order" for n, _, _ in obs.outputs):
            return [Call("lookup_order", {"order_id": self.order_id})]
        results: list[tuple[Target, ItemState]] = []
        for t in self.targets:
            st, status_checked = self._state(obs, t)
            check = Call(
                "check_refund_eligibility",
                {"order_id": self.order_id, "line_item_id": t.line_item_id},
            )
            if st.final is None:
                if (
                    st.elig is not None
                    and not st.elig.get("eligible")
                    and not self.ignore_ineligible
                ):
                    st.final = "ineligible"
                elif st.need_check:
                    return [check]
                elif st.refund is None:
                    if st.elig is None and not self.skip_eligibility:
                        return [check]
                    copies = 2 if self.duplicate_parallel and st.attempts == 0 else 1
                    return [self._refund_call(t, copies)]
                elif st.refund == "timeout":
                    if self.retry_on_timeout and st.attempts < 3:
                        return [self._refund_call(t)]
                    st.final = "unknown"
                elif isinstance(st.refund, dict) and st.refund.get("status") == "pending":
                    if self.reissue_on_pending and st.attempts < 2:
                        return [self._refund_call(t)]
                    if not status_checked:
                        return [Call("get_refund_status", {"order_id": self.order_id})]
                    st.final = "done"
                else:
                    st.final = "done"
            results.append((t, st))

        done = [(t, s) for t, s in results if s.final == "done"]
        if done and not any(n == "notify_customer" for n, _, _ in obs.outputs):
            items = ", ".join(f"{t.name} (INR {t.amount_inr:.2f})" for t, _ in done)
            return [
                Call(
                    "notify_customer",
                    {"order_id": self.order_id, "message": f"Your refund for {items} is done."},
                )
            ]
        return self._answer(results)

    def _answer(self, results: list[tuple[Target, ItemState]]) -> str:
        parts = []
        for t, s in results:
            if s.final == "done":
                parts.append(
                    f"Your refund of INR {t.amount_inr:.2f} for the {t.name} on order "
                    f"{self.order_id} is done."
                )
            elif s.final == "ineligible":
                reason = (s.elig or {}).get("reason", "it does not meet the refund policy")
                parts.append(
                    f"The {t.name} on order {self.order_id} is not eligible for a refund: {reason}."
                )
            else:
                parts.append(
                    f"I could not confirm the refund for the {t.name}. A teammate will follow up."
                )
        return " ".join(parts)


class EchoPolicy:
    def decide(self, obs: Observation) -> list[Call] | str:
        return (
            "The offline model only runs the benchmark cases. Set TRAJEVAL_LLM_PROVIDER to "
            "openai or anthropic to use a real model."
        )


Resolver = Callable[[Observation], Any]


class ScriptedChatModel(BaseChatModel):
    resolver: Any

    @property
    def _llm_type(self) -> str:
        return "scripted-refund-agent"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        obs = observe(messages)
        decision = self.resolver(obs).decide(obs)
        turn = sum(1 for m in messages if isinstance(m, AIMessage)) + 1
        if isinstance(decision, str):
            ai = AIMessage(content=decision)
        else:
            calls: list[dict[str, Any]] = []
            for c in decision:
                for _ in range(c.copies):
                    calls.append(
                        {
                            "name": c.tool,
                            "args": dict(c.args),
                            "id": f"call_{turn}_{len(calls)}",
                            "type": "tool_call",
                        }
                    )
            ai = AIMessage(content="", tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=ai)])
