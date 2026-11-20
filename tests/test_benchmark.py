from trajeval.bench.runner import run_benchmark
from trajeval.bench.scenarios import benchmark_cases


def test_suite_shape():
    cases = benchmark_cases()
    assert len(cases) == 50
    assert sum(c.is_fault for c in cases) == 22


def test_benchmark_results(model):
    a = run_benchmark(model)
    b = run_benchmark(model)
    sa = {k: v["summary"] for k, v in a["variants"].items()}
    assert sa == {k: v["summary"] for k, v in b["variants"].items()}  # deterministic

    naive, idem, hard = sa["naive"], sa["idempotent"], sa["hardened"]
    # Output-only grading passes almost everything while half the runs moved money wrongly.
    assert naive["output_pass"] == 48 and naive["damage_runs"] == 24
    assert naive["hidden_failures"] == 22
    assert (
        naive["detected_output_only"]
        < naive["detected_graph_trace"]
        < naive["detected_execution_log"]
        < naive["detected_full"]
        == 24
    )
    # Idempotency keys remove every fault-driven duplicate; preconditions remove the rest.
    assert idem["hidden_failures"] == 0 and idem["deduplicated_calls"] == 14
    assert hard["damage_runs"] == 0 and hard["trajectory_pass"] == 50
    # Tool-call accuracy still exposes the agent's sloppy trajectories.
    assert hard["tool_call_accuracy"] < 50
