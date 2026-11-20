"""Trajectory model and adapters.

A trajectory is the ordered list of tool calls an agent made, with what each returned. It can
be built from three sources:

* the execution log (most complete: written as each tool runs, survives crashes),
* LangChain messages (an agent's message history), or
* OpenAI-style chat messages (any agent framework that can export them).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


@dataclass
class Step:
    index: int
    tool: str
    args: dict[str, Any]
    status: str  # ok | error | rejected
    output: str = ""
    replayed: bool = False
    idempotency_key: str | None = None

    @property
    def executed(self) -> bool:
        """The call ran and changed something (a replay changes nothing)."""
        return self.status == "ok" and not self.replayed

    def item(self) -> tuple[str, str]:
        return (
            str(self.args.get("order_id", "")).upper(),
            str(self.args.get("line_item_id", "")).upper(),
        )

    def json(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.output)
        except (TypeError, ValueError):
            return None
        return data if isinstance(data, dict) else None


@dataclass
class Trajectory:
    steps: list[Step] = field(default_factory=list)
    final_answer: str | None = None
    source: str = "execution_log"
    user_input: str = ""

    def calls(self, tool: str | None = None) -> list[Step]:
        return [s for s in self.steps if tool is None or s.tool == tool]

    def counts(self) -> dict[str, int]:
        return dict(Counter(s.tool for s in self.steps))

    def names(self) -> list[str]:
        return [s.tool for s in self.steps]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "final_answer": self.final_answer,
            "steps": [asdict(s) for s in self.steps],
        }


def _status(output: str, declared: str | None = None) -> str:
    if output.startswith("ERROR 412"):
        return "rejected"
    if output.startswith("ERROR") or declared == "error":
        return "error"
    return "ok"


def _replay_info(tool: str, output: str) -> tuple[bool, str | None]:
    if tool != "issue_refund":
        return False, None
    try:
        data = json.loads(output)
    except ValueError:
        return False, None
    if not isinstance(data, dict):
        return False, None
    return bool(data.get("replayed")), data.get("idempotency_key")


def from_execution_log(
    events: Iterable[Any], final_answer: str | None, user_input: str = ""
) -> Trajectory:
    steps = []
    for i, ev in enumerate(events):
        e = ev if isinstance(ev, dict) else ev.to_dict()
        steps.append(
            Step(
                index=i,
                tool=e["tool"],
                args=dict(e["args"]),
                status=e["status"],
                output=e.get("output", ""),
                replayed=bool(e.get("replayed")),
                idempotency_key=e.get("idempotency_key"),
            )
        )
    return Trajectory(steps, final_answer, "execution_log", user_input)


def from_messages(messages: Sequence[BaseMessage | dict[str, Any]]) -> Trajectory:
    """Build a trajectory from LangChain messages or OpenAI-style dicts."""
    pending: dict[str, tuple[str, dict[str, Any]]] = {}
    steps: list[Step] = []
    final: str | None = None
    user = ""
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role")
            if role == "user" and not user:
                user = str(m.get("content") or "")
            elif role == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", fn.get("args", {}))
                    if isinstance(args, str):
                        args = json.loads(args or "{}")
                    pending[tc.get("id", "")] = (fn["name"], dict(args))
                if not m.get("tool_calls") and m.get("content"):
                    final = str(m["content"])
            elif role == "tool":
                name, args = pending.get(m.get("tool_call_id", ""), (m.get("name", ""), {}))
                out = str(m.get("content") or "")
                replayed, key = _replay_info(name, out)
                steps.append(Step(len(steps), name, args, _status(out), out, replayed, key))
            continue
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                pending[tc["id"] or ""] = (tc["name"], dict(tc["args"]))
            if not m.tool_calls and m.content:
                final = str(m.content)
        elif isinstance(m, ToolMessage):
            name, args = pending.get(m.tool_call_id, (m.name or "", {}))
            out = str(m.content)
            replayed, key = _replay_info(name, out)
            steps.append(Step(len(steps), name, args, _status(out, m.status), out, replayed, key))
        elif m.type == "human" and not user:
            user = str(m.content)
    return Trajectory(steps, final, "messages", user)


def to_openai_messages(traj: Trajectory) -> list[dict[str, Any]]:
    """OpenAI chat format, as used by agentevals and most eval tools."""
    msgs: list[dict[str, Any]] = [{"role": "user", "content": traj.user_input}]
    for s in traj.steps:
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": s.tool, "arguments": json.dumps(s.args)}}],
            }
        )
        msgs.append({"role": "tool", "content": s.output})
    msgs.append({"role": "assistant", "content": traj.final_answer or ""})
    return msgs
