"""S5 output: results/S5 (summary.json, deviations.csv, s5.png) and the console text."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiris.experiments import s5


def write_deviations(results: list[s5.Outcome], path: Path) -> None:
    """Every flower and node of the as-built runs (the gated, physical ones)."""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "flower", "node", "spice_v", "model_v", "dev_mv"])
        for result, sim, model in results:
            if result.parts != s5.AS_BUILT:
                continue
            for i in range(sim.shape[0]):
                for j, name in enumerate(s5.node_names()):
                    dev = (sim[i, j] - model[i, j]) * 1e3
                    row = [result.name, i + 1, name, f"{sim[i, j]:.9f}", f"{model[i, j]:.9f}"]
                    writer.writerow([*row, f"{dev:+.6f}"])


def plot(results: list[s5.CaseResult], path: Path) -> None:
    """Max |SPICE - model| per node: as-built cases, and case A's budget."""
    names = s5.node_names()
    as_built = [r for r in results if r.parts == s5.AS_BUILT]
    budget = [r for r in results if r.name == as_built[0].name and r.parts != s5.IDEAL]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    for ax, group, title in (
        (axes[0], as_built, "as built (MCP6002 level2, 1N4148), per case"),
        (axes[1], budget, f"case {as_built[0].name}: one effect at a time"),
    ):
        width = 0.8 / len(group)
        for k, r in enumerate(group):
            xs = np.arange(len(names)) + (k - (len(group) - 1) / 2) * width
            label = f"case {r.name}" if group is as_built else r.parts
            ax.bar(xs, [max(r.max_dev_mv[n], 1e-6) * 1e3 for n in names], width, label=label)
        ax.axhline(s5.LIMIT_MV * 1e3, color="black", linewidth=0.8, linestyle="--", label="limit")
        ax.set_yscale("log")
        ax.set_ylabel("max |SPICE - model| (µV)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper left", ncols=4)
    axes[1].set_xticks(np.arange(len(names)), names)
    fig.suptitle("S5: full netlist against the circuit model, 150 flowers")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_results(
    results: list[s5.Outcome], worst: dict[str, dict[str, float]], out: Path = s5.RESULTS_S5
) -> None:
    """summary.json, deviations.csv and s5.png."""
    out.mkdir(parents=True, exist_ok=True)
    plain = [r for r, _, _ in results]
    summary = {
        "limit_mv": s5.LIMIT_MV,
        "identity_limit_mv": s5.IDENTITY_LIMIT_MV,
        "passed": all(r.ok for r in plain),
        "runs": [asdict(r) for r in plain],
        "worst_case_case_a": worst,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_deviations(results, out / "deviations.csv")
    plot(plain, out / "s5.png")


def report(results: list[s5.CaseResult]) -> str:
    """The console report, one block per run."""
    lines = [f"S5: full netlist vs circuit model, 150 flowers (limit {s5.LIMIT_MV} mV)"]
    for r in results:
        verdict = "budget" if r.limit_mv is None else ("ok" if r.ok else "NOT ok")
        lines.append(
            f"  case {r.name}, {r.parts}: worst {r.worst_mv * 1e3:.2f} µV on {r.worst_node} "
            f"(flower {r.worst_flower}); ref {r.ref_dev_mv * 1e3:.2f} µV; {verdict}; "
            f"without the DR-28 terms {r.without_terms_mv * 1e3:.2f} µV"
        )
        groups = [
            f"{label} {max(r.max_dev_mv[n] for n in names) * 1e3:.2f}" for label, names in s5.GROUPS
        ]
        lines.append("    max per group (µV): " + ", ".join(groups))
    return "\n".join(lines)
