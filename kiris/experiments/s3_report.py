"""S3 output: results/S3 (summary.json, budget.csv, flips.csv, s3.png) and the console text."""

import csv
import json
from dataclasses import asdict, astuple, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiris import paths
from kiris.experiments import s3

RESULTS_S3 = paths.RESULTS_DIR / "S3"
SIGNAL = s3.NODES[4:]  # h and y: the Q1 nodes
AT_RISK_MV = 50.0  # listed in the text when the M1 margin is below this


def write(result: s3.Result, out: Path = RESULTS_S3) -> None:
    """Write the four result files."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    budget = result.budget_vs_m1
    with (out / "budget.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source", *s3.NODES])
        rows = [
            *budget.items(),
            ("rss of the above", result.budget_rss),
            ("all, vs M1", {k: v["rms_mv"] for k, v in result.vs_m1.items()}),
            ("all, vs M2", {k: v["rms_mv"] for k, v in result.vs_m2.items()}),
            (
                "all uniform 1%, vs M1",
                {k: v["rms_mv"] for k, v in result.uniform_vs_m1.items()},
            ),
        ]
        for name, values in rows:
            writer.writerow([name, *(f"{values[n]:.4f}" for n in s3.NODES)])
    flips = result.flips
    with (out / "flips.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([f.name for f in fields(s3.Flip)])
        for flip in flips:
            writer.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in astuple(flip)])
    plot(result, out / "s3.png")


def plot(result: s3.Result, path: Path) -> None:
    """Budget per source per node, and flip probability against the M1 margin."""
    budget = result.budget_vs_m1
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), width_ratios=(1.6, 1))
    xs = np.arange(len(SIGNAL))
    width = 0.85 / (len(budget) + 1)
    for k, (source, values) in enumerate(budget.items()):
        left.bar(
            xs + (k - len(budget) / 2) * width, [values[n] for n in SIGNAL], width, label=source
        )
    total = [result.vs_m1[n]["rms_mv"] for n in SIGNAL]
    left.bar(xs + (len(budget) / 2) * width, total, width, color="black", label="all")
    left.axhline(s3.Q1_LIMIT_MV, color="grey", linestyle="--", linewidth=0.8, label="Q1 5 mV")
    left.set_yscale("log")
    left.set_ylim(bottom=0.01)
    left.set_xticks(xs, SIGNAL)
    left.set_ylabel("RMS error vs M1 (mV)")
    left.set_title("h and y before calibration: each source alone, and all", fontsize=10)
    left.legend(fontsize=7, ncols=3)
    flips = result.flips
    margin = [f.m1_margin_mv for f in flips]
    right.scatter(margin, [f.p_flip for f in flips], s=12, label="normal 0.85%")
    right.scatter(margin, [f.p_flip_uniform for f in flips], s=12, marker="x", label="uniform 1%")
    right.set_xscale("log")
    right.set_xlabel("M1 top-two margin (mV)")
    right.set_ylabel("P(class differs from M1)")
    right.set_title("flowers at risk", fontsize=10)
    right.legend(fontsize=8)
    fig.suptitle(f"S3: Monte Carlo, {result.trials} trials x 150 flowers")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _row(label: str, values: dict[str, float]) -> str:
    return f"  {label:<24}" + " ".join(f"{values[n]:7.2f}" for n in SIGNAL)


def text(result: s3.Result) -> str:
    """The console report."""
    lines = [f"S3: {result.trials} trials (seed {result.seed}), RMS error in mV"]
    lines.append(f"  {'':<24}" + " ".join(f"{n:>7}" for n in SIGNAL))
    for source, values in result.budget_vs_m1.items():
        lines.append(_row(source + " alone", values))
    lines.append(_row("rss of sources", result.budget_rss))
    for key, label in (
        ("vs_m1", "all vs M1"),
        ("vs_m2", "all vs M2"),
        ("uniform_vs_m1", "uniform 1% vs M1"),
    ):
        stats = getattr(result, key)
        lines.append(_row(label, {k: v["rms_mv"] for k, v in stats.items()}))
        lines.append(_row("  95th percentile", {k: v["p95_mv"] for k, v in stats.items()}))
    flips = result.flips
    risky = [f for f in flips if f.p_flip > 0 or f.m1_margin_mv < AT_RISK_MV]
    lines.append(f"flowers that flip in any trial, or M1 margin < {AT_RISK_MV:g} mV: {len(risky)}")
    for f in sorted(risky, key=lambda f: f.m1_margin_mv):
        lines.append(
            f"  flower {f.flower:>3} (class {f.m1_class}): margin M1 {f.m1_margin_mv:.1f} mV, "
            f"M2 {f.m2_margin_mv:.1f} mV; P(flip) {f.p_flip:.3f} (uniform {f.p_flip_uniform:.3f})"
        )
    r = result.ranges
    for name, g in r.signal_nodes.items():
        lines.append(
            f"  range {name}: max {g['max_v']:.3f} V, 99th pct {g['p99_v']:.3f} V, "
            f"trials over 1.5 V {g['trials_over']:.1%}"
        )
    lines.append(
        f"  ADC: highest absolute {r.adc_max_abs_v:.3f} V (ceiling {s3.ADC_CEILING}), "
        f"trials over {r.adc_trials_over:.1%}; hidden op-amp pin headroom "
        f"{r.hidden_pin_min_headroom_v * 1e3:.0f} mV at least (DR-6)"
    )
    for name, load in result.adc_load.items():
        lines.append(
            f"  ADC load on {name} when off: R {load['r_off_ohms']:.0f} ohm, "
            f"{load['mv_per_ua']:.2f} mV per uA; 0.1 mV at {load['na_for_0p1_mv']:.0f} nA"
        )
    lines.append("calibrated residual (jig 0.0287%, ADC step), RMS mV, by Vos accuracy:")
    for sd, values in result.calibrated.items():
        lines.append(_row(f"Vos known to {sd}", values))
    lines.append(
        f"  (Q1 limit {s3.Q1_LIMIT_MV:g} mV RMS per node; S5 effects and ADC noise excluded)"
    )
    return "\n".join(lines)
