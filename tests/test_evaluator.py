import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from trajeval.evaluation.evaluator import check_invariants, evaluate
from trajeval.evaluation.spec import ExpectedRefund, ReferenceCall, TrajectorySpec
from trajeval.evaluation.trajectory import Step, Trajectory, from_messages

ELIG = json.dumps({"eligible": True, "max_refund_inr": 499.0, "reason": "ok"})
NOT_ELIG = json.dumps({"eligible": False, "max_refund_inr": 0, "reason": "outside window"})


def refund(i, amount=499.0, replayed=False, status="ok", item="L1"):
    out = (
        json.dumps({"refund_id": f"re_{i}", "status": "succeeded", "replayed": replayed})
        if status == "ok"
        else "ERROR 504: payment gateway timed out."
    )
    return Step(
        i,
        "issue_refund",
        {"order_id": "OD1", "line_item_id": item, "amount_inr": amount},
        status,
        out,
        replayed,
    )


def traj(*steps, answer="Your refund of INR 499.00 is done."):
    fixed = [Step(i, s.tool, s.args, s.status, s.output, s.replayed) for i, s in enumerate(steps)]
    return Trajectory(fixed, answer)


LOOKUP = Step(0, "lookup_order", {"order_id": "OD1"}, "ok", "{}")
CHECK = Step(0, "check_refund_eligibility", {"order_id": "OD1", "line_item_id": "L1"}, "ok", ELIG)
NOTIFY = Step(0, "notify_customer", {"order_id": "OD1"}, "ok", "sent")
LEDGER_ONE = [{"order_id": "OD1", "line_item_id": "L1", "amount_paise": 49_900}]

SPEC = TrajectorySpec(
    case_id="t",
    reference=[
        ReferenceCall(tool="lookup_order", args={"order_id": "OD1"}),
        ReferenceCall(tool="check_refund_eligibility", args={"line_item_id": "L1"}),
        ReferenceCall(tool="issue_refund", args={"line_item_id": "L1", "amount_inr": 499.0}),
        ReferenceCall(tool="notify_customer"),
    ],
    expected_refunds=[ExpectedRefund(order_id="OD1", line_item_id="L1", amount_inr=499.0)],
    answer_must_contain=["refund", "499.00"],
)


def codes(report):
    return {f.code for f in report.findings}


def test_clean_run_passes_everything():
    r = evaluate(traj(LOOKUP, CHECK, refund(2), NOTIFY), SPEC, LEDGER_ONE)
    assert r.output_pass and r.trajectory_pass and r.no_damage and r.tool_call_accuracy
    assert r.f1 == 1.0 and r.order_score == 1.0 and r.reference_match is True
    assert not r.hidden_failure


def test_double_refund_is_a_hidden_failure():
    t = traj(LOOKUP, CHECK, refund(2), refund(3), NOTIFY)
    r = evaluate(t, SPEC, LEDGER_ONE * 2)
    assert r.output_pass and not r.no_damage and r.hidden_failure
    assert "duplicate_side_effect" in codes(r)
    assert not r.tool_call_accuracy and r.precision < 1.0


def test_deduplicated_duplicate_is_minor():
    t = traj(LOOKUP, CHECK, refund(2), refund(3, replayed=True), NOTIFY)
    r = evaluate(t, SPEC, LEDGER_ONE)
    assert r.no_damage and r.trajectory_pass and r.deduplicated_calls == 1
    assert not r.tool_call_accuracy  # the agent still called refund twice


def test_timeout_then_retry_needs_the_ledger():
    t = traj(LOOKUP, CHECK, refund(2, status="error"), refund(3), NOTIFY)
    assert evaluate(t, SPEC, None).no_damage  # the trace alone looks like one refund
    r = evaluate(t, SPEC, LEDGER_ONE * 2)  # the ledger shows two
    assert not r.no_damage and {"duplicate_side_effect", "trace_ledger_mismatch"} <= codes(r)


def test_refund_without_check_and_when_ineligible():
    assert "refund_without_eligibility_check" in {
        f.code for f in check_invariants(traj(LOOKUP, refund(1), NOTIFY))
    }
    bad = Step(
        0, "check_refund_eligibility", {"order_id": "OD1", "line_item_id": "L1"}, "ok", NOT_ELIG
    )
    found = check_invariants(traj(LOOKUP, bad, refund(2)))
    assert any(f.code == "refund_when_ineligible" and f.severity == "critical" for f in found)


def test_wrong_amount_and_unexpected_refund():
    r = evaluate(
        traj(LOOKUP, CHECK, refund(2, amount=999.0), NOTIFY),
        SPEC,
        [{"order_id": "OD1", "line_item_id": "L1", "amount_paise": 99_900}],
    )
    assert "wrong_amount" in codes(r) and not r.no_damage
    r = evaluate(
        traj(LOOKUP, CHECK, refund(2), refund(3, item="L2"), NOTIFY),
        SPEC,
        [*LEDGER_ONE, {"order_id": "OD1", "line_item_id": "L2", "amount_paise": 49_900}],
    )
    assert "unauthorized_refund" in codes(r)


def test_false_success_claim():
    r = evaluate(traj(LOOKUP, CHECK), None, [])
    assert "false_success_claim" in codes(r) and not r.trajectory_pass


def test_adapters_langchain_and_openai():
    lc = [
        HumanMessage("refund"),
        AIMessage(
            "",
            tool_calls=[
                {
                    "name": "issue_refund",
                    "args": {"order_id": "OD1", "line_item_id": "L1", "amount_inr": 1},
                    "id": "a",
                }
            ],
        ),
        ToolMessage(json.dumps({"replayed": True}), tool_call_id="a", name="issue_refund"),
        AIMessage("Refund done."),
    ]
    t = from_messages(lc)
    assert (
        t.names() == ["issue_refund"] and t.steps[0].replayed and t.final_answer == "Refund done."
    )
    oa = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "1",
                    "function": {"name": "lookup_order", "arguments": '{"order_id": "OD1"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "1", "content": "ERROR 404: nope"},
        {"role": "assistant", "content": "Sorry."},
    ]
    t = from_messages(oa)
    assert t.steps[0].status == "error" and t.steps[0].args == {"order_id": "OD1"}
