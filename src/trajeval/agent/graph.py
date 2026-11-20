"""LangGraph refund agent.

    START -> agent --(tool calls)--> tools --> agent --(final answer)--> END

The tools node runs each call with the run's ``RunContext``, writes a ``ToolEvent`` to the
execution log as soon as the tool returns, and only then hands results back to the graph.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from trajeval.agent.context import RunContext, SimulatedCrash, ToolEvent
from trajeval.agent.tools import CURRENT_RUN

SYSTEM_PROMPT = (
    "You are a customer support agent for an Indian e-commerce store. You can look up orders, "
    "check refund eligibility, issue refunds, check refund status, message the customer and "
    "escalate to a human. Always check eligibility before refunding. Refund only the item the "
    "customer asks about, for its price. Amounts are in INR. When done, tell the customer "
    "exactly what happened."
)

ContextProvider = Callable[[str], RunContext]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int


def _status(output: str) -> str:
    if output.startswith("ERROR 412"):
        return "rejected"
    return "error" if output.startswith("ERROR") else "ok"


def build_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    context_for: ContextProvider,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    by_name = {t.name: t for t in tools}
    bound = model.bind_tools(list(tools))
    system = SystemMessage(content=system_prompt)

    def agent(state: AgentState) -> dict[str, Any]:
        ai = bound.invoke([system, *state.get("messages", [])])
        return {"messages": [ai]}

    def run_tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        ctx = context_for(str(config["configurable"]["thread_id"]))
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        step = int(state.get("steps", 0)) + 1
        out: list[ToolMessage] = []
        crash = False
        for call in last.tool_calls:
            name, args = call["name"], dict(call.get("args") or {})
            tool = by_name.get(name)
            before = ctx.payments.transport_attempts
            started = time.perf_counter()
            token = CURRENT_RUN.set(ctx)
            try:
                if tool is None:
                    output = f"ERROR: unknown tool {name!r}."
                else:
                    output = str(tool.invoke(args))
            except Exception as exc:  # report to the model, never crash the run on a tool bug
                output = f"ERROR: {type(exc).__name__}: {exc}"
            finally:
                CURRENT_RUN.reset(token)
            status = _status(output)
            replayed, key = False, None
            if name == "issue_refund" and status == "ok":
                data = json.loads(output)
                replayed, key = bool(data.get("replayed")), data.get("idempotency_key")
            ctx.log.append(
                ToolEvent(
                    seq=ctx.log.next_seq(),
                    run_id=ctx.run_id,
                    step=step,
                    tool=name,
                    args=args,
                    status=status,
                    output=output[:2000],
                    replayed=replayed,
                    idempotency_key=key,
                    transport_attempts=ctx.payments.transport_attempts - before,
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )
            )
            if (
                name == "issue_refund"
                and status == "ok"
                and not replayed
                and ctx.crash_after_refunds > 0
            ):
                ctx.crash_after_refunds -= 1
                crash = True
            out.append(
                ToolMessage(
                    content=output,
                    tool_call_id=call["id"] or f"{name}-{step}",
                    name=name,
                    status="error" if status != "ok" else "success",
                )
            )
        if crash:
            # The refund is committed at the provider and logged, but this node's result is
            # never checkpointed. On resume LangGraph runs the node again.
            raise SimulatedCrash("process killed after the payment committed")
        return {"messages": out, "steps": step}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)
