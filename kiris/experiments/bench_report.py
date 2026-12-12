"""BENCH sweep results: summary.json, a figure and the console report (roadmap 5.2, Q15).

A real sweep uses the newest C0 calibration file (Q11) and records which; a fake
sweep uses the identity, since the fake ADC has no gain error for C0 to remove. The
model's Vos always comes from the real C1 run, so it always gets C0.
"""

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiris import calibration, paths
from kiris.convert import IDENTITY, Calibration
from kiris.experiments import bench_model
from kiris.experiments.bench import INPUTS
from kiris.experiments.bench_analysis import (
    KINK_LIMIT_MV,
    OUT_OFF_V,
    PROJECT_RMS_MV,
    SLOPE_LIMIT_PCT,
    BenchResult,
    analyse,
    load,
)
from kiris.rawdata import read_metadata

RESULTS_BENCH = paths.RESULTS_DIR / "BENCH"


def calibration_for(folder: Path) -> tuple[Calibration, str]:
    """The newest C0 file for a real run; the identity for a fake one."""
    if read_metadata(folder).get("fake"):
        return IDENTITY, "identity (fake run)"
    path = calibration.newest()
    return calibration.load_c0(path), path.name


def plot(result: BenchResult, path: Path) -> None:
    """h against the swept input with the model, the residuals, and the op-amp output."""
    k = INPUTS.index(result.swept)
    fig, (top, mid, low) = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    for direction, marker in (("up", "o"), ("down", "x")):
        pts = [p for p in result.points if p.direction == direction and not p.clipped]
        x = np.array([p.x[k] for p in pts])
        top.plot(x, [p.h for p in pts], marker, ms=4, mfc="none", label=f"measured, {direction}")
        mid.plot(x, [p.residual_mv for p in pts], marker, ms=4, mfc="none", label=direction)
        low.plot(
            [p.x[k] for p in pts if p.out is not None],
            [p.out for p in pts if p.out is not None],
            marker,
            ms=4,
            mfc="none",
        )
    order = sorted(result.points, key=lambda p: p.x[k])
    top.plot([p.x[k] for p in order], [p.model_h for p in order], "-", lw=1, label="model")
    top.set_ylabel("h - ref (V)")
    top.legend()
    top.set_title(f"{result.run_id}: sweep {result.swept}, calibration {result.calibration}")
    mid.axhline(0, color="grey", lw=0.5)
    mid.set_ylabel("measured - model (mV)")
    mid.legend()
    low.axhspan(*OUT_OFF_V, color="grey", alpha=0.2)
    low.set_ylabel("op-amp output - ref (V)")
    low.set_xlabel(f"{result.swept} - ref (V)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_results(result: BenchResult, out: Path = RESULTS_BENCH) -> Path:
    """summary.json and bench.png, regenerated from the raw run (Q15)."""
    folder = out / result.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    plot(result, folder / "bench.png")
    return folder


def _fmt(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def report(result: BenchResult) -> str:
    """The console summary."""
    ok = {True: "ok", False: "NOT ok"}
    lines = [
        f"BENCH {result.run_id}: sweep {result.swept}, calibration {result.calibration}, "
        f"Vos {result.model_off_mv:+.2f} mV ({result.model['vos_run']})",
        f"  slope {_fmt(result.slope, '.5f')} vs model {result.model_slope:.5f}: "
        f"{_fmt(result.slope_error_pct, '+.3f')}% (limit {SLOPE_LIMIT_PCT}%) "
        f"{ok[result.slope_ok]}",
        f"  off level {_fmt(result.off_level_mv, '+.2f')} mV vs Vos {result.model_off_mv:+.2f} mV",
        f"  kink {_fmt(result.kink_mv, '+.1f')} mV vs model {result.model_kink_mv:+.1f} mV: "
        f"{_fmt(result.kink_diff_mv, '+.2f')} mV (limit {KINK_LIMIT_MV} mV) {ok[result.kink_ok]}",
        f"  op-amp output when off {_fmt(result.out_off_v, '+.3f')} V "
        f"(limit {OUT_OFF_V[0]} to {OUT_OFF_V[1]} V) {ok[result.out_off_ok]}",
        f"  residual rms {result.rms_mv:.2f} mV, max {result.max_abs_mv:.2f} mV, "
        f"on and off only {result.rms_on_off_mv:.2f} mV (project goal {PROJECT_RMS_MV} mV)",
        f"  up-down max {_fmt(result.up_down_max_mv, '.2f')} mV; hold sd "
        + ", ".join(f"{k} {v:.2f}" for k, v in result.hold_sd_mv.items())
        + f" mV; slow {result.slow}",
    ]
    if result.clipped:
        lines.append(f"  clipped at codes {result.clipped} (not fitted)")
    lines += [f"  warning: {w}" for w in result.warnings]
    return "\n".join(lines)


def run(
    folder: Path, out: Path = RESULTS_BENCH, bench_file: Path = bench_model.BENCH_FILE
) -> BenchResult:
    """Analyse one BENCH run folder against the model and write its results."""
    cal, name = calibration_for(folder)
    model = bench_model.load(calibration.load_c0(), bench_file)
    result = analyse(*load(folder), model, cal, name)
    write_results(result, out)
    return result
