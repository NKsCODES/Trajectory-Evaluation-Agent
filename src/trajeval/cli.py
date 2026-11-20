"""Command line: ``trajeval serve``, ``payments``, ``eval``, ``score``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from trajeval.config import Settings

app = typer.Typer(add_completion=False, help="Trajectory evaluation agent.")


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    """Start the agent service API."""
    import uvicorn

    uvicorn.run(
        "trajeval.api.app:app_factory",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        proxy_headers=True,
    )


@app.command()
def payments(host: str = "0.0.0.0", port: int = 8001) -> None:
    """Start the mock payment provider (Stripe-style idempotency)."""
    import uvicorn

    uvicorn.run("trajeval.payments.api:app_factory", factory=True, host=host, port=port)


@app.command("eval")
def run_eval(
    out: Path = typer.Option(Path("reports"), help="Output directory."),
    provider: str = typer.Option("fake", help="fake | openai | anthropic"),
    model: str = typer.Option("", help="Model name for real providers."),
    max_damage_rate: float = typer.Option(
        1.0, help="CI gate: fail if the hardened variant's damage rate is above this."
    ),
    min_hidden_detected: float = typer.Option(
        0.0, help="CI gate: fail if full evaluation catches less than this share of damage."
    ),
) -> None:
    """Run the 50-case benchmark under the naive, idempotent and hardened variants."""
    from trajeval.agent.llm import build_chat_model
    from trajeval.bench.report import write_reports
    from trajeval.bench.runner import run_benchmark

    chat = build_chat_model(Settings(llm_provider=provider, llm_model=model))  # type: ignore[arg-type]
    bench = run_benchmark(chat)
    files = write_reports(bench, out)
    for name, data in bench["variants"].items():
        s = data["summary"]
        typer.echo(
            f"{name:11s} output ok {s['output_pass']:2d}/50  damage {s['damage_runs']:2d}  "
            f"hidden {s['hidden_failures']:2d}  extra refunds {s['extra_refunds']:2d}  "
            f"tool-call accuracy {s['tool_call_accuracy']:2d}/50"
        )
    typer.echo("reports: " + ", ".join(str(p) for p in files.values()))
    hard = bench["variants"]["hardened"]["summary"]
    naive = bench["variants"]["naive"]["summary"]
    caught = naive["detected_full"] / naive["damage_runs"] if naive["damage_runs"] else 1.0
    if hard["damage_rate"] > max_damage_rate or caught < min_hidden_detected:
        typer.echo("FAIL: benchmark gate", err=True)
        raise typer.Exit(1)


@app.command()
def score(trace: Path, spec: Path | None = None, ledger: Path | None = None) -> None:
    """Evaluate a trajectory file (OpenAI-style messages JSON) against an optional spec."""
    from trajeval.evaluation.evaluator import evaluate
    from trajeval.evaluation.spec import TrajectorySpec
    from trajeval.evaluation.trajectory import from_messages

    traj = from_messages(json.loads(trace.read_text()))
    s = TrajectorySpec.model_validate_json(spec.read_text()) if spec else None
    led = json.loads(ledger.read_text()) if ledger else None
    report = evaluate(traj, s, led)
    typer.echo(report.model_dump_json(indent=2))
    if not report.trajectory_pass:
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
