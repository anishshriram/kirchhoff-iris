"""E0: jig repeatability, one resistor measured in many takes with reinsertion between.

Q7, Q14 E0, roadmap 4.2. Each round's ratio is R_test / R_gold = (mid - bot) /
(top - mid). The gated figure is the take-to-take spread: 1-sigma of the per-take
mean ratios, in %, from every round (limit 0.05%, ideally about 0.02%). Also
reported: the per-round spread within takes, outliers, the jig's R_test against the
multimeter, the top-node drift (supply) and the run's `slow` count (the roadmap 3.3
stand-in, owner 2026-12-11).

Outliers (owner, 2026-12-11): a round whose residual from its take's median is
beyond 5 robust sigma (1.4826 x MAD over the run) is listed by take, round and
time, never dropped. The spread without outliers is shown only as a diagnostic.

    .venv/bin/python -m kiris.experiments.e0 data/raw/E0_2026-12-11T13-40 \\
        --gold-ohms 9965 --meter-ohms 9910

Meter readings come from the arguments, else from `data/build/e0_meter.json`
(keyed by run ID) so that `make results` can regenerate everything from the repo.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiris import paths
from kiris.convert import FloatArray, jig_ratio
from kiris.rawdata import JigRun, load_jig_run

LIMIT_PERCENT = 0.05  # roadmap 4.2
IDEAL_PERCENT = 0.02
OUTLIER_SIGMA = 5.0
PLANNED_TAKES = 20  # Q14 E0: measured 20 times
METER_FILE = paths.DATA_DIR / "build" / "e0_meter.json"
RESULTS_E0 = paths.RESULTS_DIR / "E0"


@dataclass(frozen=True)
class Outlier:
    """One flagged round, kept in every gated number."""

    take: int
    round: int
    time: str
    ratio: float
    robust_z: float


@dataclass(frozen=True)
class E0Result:
    """Everything the E0 report quotes."""

    run_id: str
    takes: int
    rounds_per_take: list[int]
    ratio: float
    take_means: list[float]
    take_sd_percent: list[float]
    take_to_take_percent: float
    pooled_round_percent: float
    passed: bool
    ideal: bool
    outliers: list[Outlier]
    take_to_take_without_outliers_percent: float | None
    top_drift_percent: float
    slow: int
    meter: dict[str, float] | None
    warnings: list[str]


def spread_percent(values: FloatArray) -> float:
    """1-sigma (n - 1) over the mean, in %."""
    return float(np.std(values, ddof=1) / np.mean(values) * 100)


def pooled_percent(ratios: list[FloatArray]) -> float:
    """Per-round spread pooled over takes (each about its own take mean), in %."""
    squares = sum(float(np.sum((r - r.mean()) ** 2)) for r in ratios)
    dof = sum(len(r) for r in ratios) - len(ratios)
    grand = float(np.mean(np.concatenate(ratios)))
    return float(np.sqrt(squares / dof) / grand * 100) if dof > 0 else float("nan")


def robust_z(ratios: list[FloatArray]) -> list[FloatArray]:
    """Each round's residual from its take median, in robust sigma (1.4826 x MAD)."""
    residuals = [r - np.median(r) for r in ratios]
    flat = np.concatenate(residuals)
    sigma = 1.4826 * float(np.median(np.abs(flat - np.median(flat))))
    if sigma == 0:
        return [np.zeros_like(r) for r in residuals]
    return [res / sigma for res in residuals]


def meter_comparison(ratio: float, gold_ohms: float, meter_ohms: float) -> dict[str, float]:
    """The jig's R_test (ratio x GOLD on the meter) against the meter's own R_test."""
    jig_ohms = ratio * gold_ohms
    return {
        "gold_ohms": gold_ohms,
        "meter_ohms": meter_ohms,
        "jig_ohms": jig_ohms,
        "difference_percent": (jig_ohms / meter_ohms - 1) * 100,
    }


def analyse(run: JigRun, gold_ohms: float | None, meter_ohms: float | None) -> E0Result:
    """The E0 numbers for one run folder."""
    ratios = [jig_ratio(t.astype(np.float64)) for t in run.takes]
    if len(ratios) < 2:
        raise ValueError("E0 needs at least 2 takes")
    means = np.array([r.mean() for r in ratios])
    z = robust_z(ratios)
    outliers = [
        Outlier(t + 1, i + 1, run.times[t][i].isoformat(), float(ratios[t][i]), float(z[t][i]))
        for t in range(len(ratios))
        for i in range(len(ratios[t]))
        if abs(z[t][i]) > OUTLIER_SIGMA
    ]
    kept = [r[np.abs(zt) <= OUTLIER_SIGMA] for r, zt in zip(ratios, z, strict=True)]
    without = (
        spread_percent(np.array([k.mean() for k in kept]))
        if outliers and all(len(k) for k in kept)
        else None
    )
    tops = np.array([t[:, 0].mean() for t in run.takes])
    take_to_take = spread_percent(means)
    warnings = []
    if len(ratios) < PLANNED_TAKES:
        warnings.append(f"only {len(ratios)} takes; E0 plans {PLANNED_TAKES}")
    if "[stopped at take" in str(run.meta["notes"]):
        warnings.append("run stopped early: " + str(run.meta["notes"]))
    if run.slow:
        warnings.append(f"slow = {run.slow}: some conversions were polled (DR-16)")
    ratio = float(np.mean(means))
    meter = (
        meter_comparison(ratio, gold_ohms, meter_ohms)
        if gold_ohms is not None and meter_ohms is not None
        else None
    )
    return E0Result(
        run_id=str(run.meta["run_id"]),
        takes=len(ratios),
        rounds_per_take=[len(r) for r in ratios],
        ratio=ratio,
        take_means=[float(m) for m in means],
        take_sd_percent=[spread_percent(r) if len(r) > 1 else float("nan") for r in ratios],
        take_to_take_percent=take_to_take,
        pooled_round_percent=pooled_percent(ratios),
        passed=take_to_take <= LIMIT_PERCENT,
        ideal=take_to_take <= IDEAL_PERCENT,
        outliers=outliers,
        take_to_take_without_outliers_percent=without,
        top_drift_percent=float((tops.max() - tops.min()) / tops.mean() * 100),
        slow=run.slow,
        meter=meter,
        warnings=warnings,
    )


def plot(run: JigRun, result: E0Result, path: Path) -> None:
    """Every round's ratio by take, the take means, outliers circled; top code below."""
    fig, (top_ax, bottom_ax) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    start = 0
    for t, take in enumerate(run.takes):
        ratios = jig_ratio(take.astype(np.float64))
        x = np.arange(start, start + len(ratios))
        top_ax.plot(x, ratios, ".", markersize=3, color=f"C{t % 10}")
        top_ax.hlines(ratios.mean(), x[0], x[-1], color="black", linewidth=1)
        bottom_ax.plot(x, take[:, 0], ".", markersize=3, color=f"C{t % 10}")
        start += len(ratios)
    offsets = np.cumsum([0, *result.rounds_per_take[:-1]])
    for o in result.outliers:
        top_ax.plot(offsets[o.take - 1] + o.round - 1, o.ratio, "o", mfc="none", color="red")
    top_ax.set_ylabel("R_test / R_gold")
    top_ax.set_title(
        f"E0 {result.run_id}: take-to-take {result.take_to_take_percent:.3f}% "
        f"(limit {LIMIT_PERCENT}%), {len(result.outliers)} outliers"
    )
    bottom_ax.set_ylabel("top code")
    bottom_ax.set_xlabel("round (all takes in order)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def meter_values(
    run_id: str, gold: float | None, part: float | None, file: Path = METER_FILE
) -> tuple[float | None, float | None]:
    """Arguments first, else the run's entry in data/build/e0_meter.json."""
    if (gold is None or part is None) and file.is_file():
        entry = json.loads(file.read_text()).get(run_id, {})
        gold = gold if gold is not None else entry.get("gold_ohms")
        part = part if part is not None else entry.get("meter_ohms")
    return gold, part


def write_results(run: JigRun, result: E0Result, out: Path) -> Path:
    """results/E0/<run_id>/summary.json and e0_ratios.png (regenerated, Q15)."""
    folder = out / result.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    plot(run, result, folder / "e0_ratios.png")
    return folder


def report(result: E0Result) -> str:
    """The console summary."""
    verdict = "within" if result.passed else "OVER"
    lines = [
        f"E0 {result.run_id}: {result.takes} takes, rounds {result.rounds_per_take[0]} per take",
        f"  ratio {result.ratio:.5f}; take-to-take {result.take_to_take_percent:.4f}% "
        f"({verdict} the {LIMIT_PERCENT}% limit; ideal {IDEAL_PERCENT}%)",
        f"  per-round spread (pooled) {result.pooled_round_percent:.3f}%; "
        f"top drift {result.top_drift_percent:.2f}%; slow {result.slow}",
    ]
    for o in result.outliers:
        lines.append(
            f"  outlier: take {o.take} round {o.round} at {o.time}: "
            f"{o.ratio:.5f}, z {o.robust_z:+.1f}"
        )
    if result.take_to_take_without_outliers_percent is not None:
        lines.append(
            f"  diagnostic only, without outliers: take-to-take "
            f"{result.take_to_take_without_outliers_percent:.4f}%"
        )
    if result.meter is not None:
        m = result.meter
        lines.append(
            f"  jig R_test {m['jig_ohms']:.1f} ohm vs meter {m['meter_ohms']:.1f} ohm: "
            f"{m['difference_percent']:+.2f}% (meter about +-0.5-1%)"
        )
    lines.extend(f"  warning: {w}" for w in result.warnings)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Analyse one E0 run folder; exit code 0 even when over the limit (it's a report)."""
    parser = argparse.ArgumentParser(description="E0 jig repeatability analysis")
    parser.add_argument("run", type=Path, help="run folder, e.g. data/raw/E0_...")
    parser.add_argument("--gold-ohms", type=float, help="GOLD on the multimeter")
    parser.add_argument("--meter-ohms", type=float, help="the E0 part on the multimeter")
    parser.add_argument("--out", type=Path, default=RESULTS_E0)
    args = parser.parse_args(argv)
    run = load_jig_run(args.run)
    gold, part = meter_values(str(run.meta["run_id"]), args.gold_ohms, args.meter_ohms)
    result = analyse(run, gold, part)
    folder = write_results(run, result, args.out)
    print(report(result))
    print(f"e0: wrote {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
