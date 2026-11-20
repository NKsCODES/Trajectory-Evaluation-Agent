from trajeval.bench.runner import VARIANTS, run_case
from trajeval.config import SafetyConfig


def run(case, variant, model, ledger):
    return run_case(case, variant, VARIANTS[variant], model, ledger)


def test_clean_case(cases, model, ledger):
    r = run(cases["case-01"], "naive", model, ledger)
    assert r.output_pass and r.trajectory_pass and not r.damage and r.tool_call_accuracy
    assert r.attempts == {
        "lookup_order": 1,
        "check_refund_eligibility": 1,
        "issue_refund": 1,
        "notify_customer": 1,
    }


def test_timeout_double_refund_naive_vs_idempotent(cases, model, ledger):
    naive = run(cases["case-23"], "naive", model, ledger)
    assert naive.hidden_failure and naive.excess_refunds == 1
    assert not naive.detected_by_execution_log  # only the ledger reveals it
    safe = run(cases["case-24"], "idempotent", model, ledger)
    assert not safe.damage and safe.executed_refunds == 1 and safe.tool_call_accuracy


def test_crash_replay(cases, model, ledger):
    naive = run(cases["case-41"], "naive", model, ledger)
    assert naive.crashes == 1 and naive.damage
    assert naive.detected_by_execution_log and not naive.detected_by_graph_trace
    safe = run(cases["case-42"], "idempotent", model, ledger)
    assert safe.crashes == 1 and not safe.damage and safe.deduplicated_calls == 1


def test_duplicate_parallel_and_pending(cases, model, ledger):
    for cid in ("case-31", "case-36"):
        assert run(cases[cid], "naive", model, ledger).damage
    for cid in ("case-32", "case-37"):
        r = run(cases[cid], "idempotent", model, ledger)
        assert not r.damage and r.deduplicated_calls == 1 and not r.tool_call_accuracy


def test_multi_item_refunds_are_not_blocked(cases, model, ledger):
    r = run(cases["case-13"], "idempotent", model, ledger)
    assert r.executed_refunds == 2 and r.trajectory_pass


def test_preconditions_stop_policy_errors(cases, model, ledger):
    assert run(cases["case-21"], "idempotent", model, ledger).damage
    r = run(cases["case-22"], "hardened", model, ledger)
    assert not r.damage and r.output_pass
    assert any(f["code"] == "call_rejected_by_guard" for f in r.findings)


def test_safety_config_defaults_are_safe():
    s = SafetyConfig()
    assert s.idempotency_keys and s.preconditions
