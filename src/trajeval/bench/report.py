"""Write benchmark artifacts: JSON, Markdown and charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LABELS = {
    "naive": "Naive agent",
    "idempotent": "Idempotency keys",
    "hardened": "Keys + preconditions",
}


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n:.0%})" if n else "0"


def markdown(bench: dict[str, Any]) -> str:
    v = bench["variants"]
    lines = [
        "# Trajectory evaluation benchmark",
        "",
        "50 refund cases: 20 healthy, 4 ineligible, 22 with injected faults (gateway timeout",
        "after commit, duplicate tool call, pending status, crash and resume) and 4 with agent",
        "policy errors. Offline scripted model, deterministic.",
        "",
        "| Variant | Output-only pass | Trajectory pass | Runs with money damage | Hidden failures "
        "| Extra refunds | Extra INR | Tool-call accuracy | Duplicate calls deduplicated |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, data in v.items():
        s = data["summary"]
        n = s["cases"]
        lines.append(
            f"| {LABELS.get(name, name)} | {_pct(s['output_pass'], n)} | "
            f"{_pct(s['trajectory_pass'], n)} | {_pct(s['damage_runs'], n)} | "
            f"{_pct(s['hidden_failures'], n)} | {s['extra_refunds']} | {s['extra_inr']:,.2f} | "
            f"{_pct(s['tool_call_accuracy'], n)} | {s['deduplicated_calls']} |"
        )
    if "naive" in v:
        s = v["naive"]["summary"]
        d = s["detected_full"]
        lines += [
            "",
            "## Which evaluation layer catches the damage (naive agent)",
            "",
            "| Evaluation | Damaging runs caught |",
            "|---|---|",
            f"| Final answer only | {_pct(s['detected_output_only'], d)} |",
            f"| Trajectory from the agent's message history | "
            f"{_pct(s['detected_graph_trace'], d)} |",
            f"| Trajectory from the tool execution log | {_pct(s['detected_execution_log'], d)} |",
            f"| Execution log reconciled with the payment ledger | {_pct(d, d)} |",
        ]
    lines += [
        "",
        "## By category",
        "",
        "| Category | Cases | " + " | ".join(f"{LABELS.get(k, k)} damage" for k in v) + " |",
        "|---|---|" + "---|" * len(v),
    ]
    cats = v[next(iter(v))]["by_category"]
    for i, row in enumerate(cats):
        vals = " | ".join(str(v[k]["by_category"][i]["damage_runs"]) for k in v)
        lines.append(f"| {row['category']} | {row['cases']} | {vals} |")
    return "\n".join(lines) + "\n"


def charts(bench: dict[str, Any], out_dir: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    names = list(bench["variants"])
    labels = [LABELS.get(n, n) for n in names]
    out = []
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    x = range(len(names))
    passed = [bench["variants"][n]["summary"]["output_pass"] for n in names]
    damage = [bench["variants"][n]["summary"]["damage_runs"] for n in names]
    w = 0.36
    b1 = ax.bar(
        [i - w / 2 for i in x], passed, w, color="#b8bfcc", label="Final answer looks right"
    )
    b2 = ax.bar(
        [i + w / 2 for i in x], damage, w, color="#c2410c", label="Money damage in trajectory"
    )
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(bar.get_height())}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("runs out of 50")
    ax.set_title("Output-only grading misses the damage", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = out_dir / "output_vs_trajectory.png"
    fig.savefig(path)
    plt.close(fig)
    out.append(path)
    return out


def write_reports(bench: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "results": out_dir / "benchmark_results.json",
        "summary": out_dir / "benchmark_summary.json",
        "markdown": out_dir / "BENCHMARK.md",
    }
    files["results"].write_text(json.dumps(bench, indent=2, default=str))
    files["summary"].write_text(
        json.dumps({n: d["summary"] for n, d in bench["variants"].items()}, indent=2, default=str)
    )
    files["markdown"].write_text(markdown(bench))
    for p in charts(bench, out_dir):
        files[p.stem] = p
    return files
