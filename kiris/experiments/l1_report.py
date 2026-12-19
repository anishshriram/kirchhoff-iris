"""C2 and C4 results: summary.json, a C4 figure and the console reports (Q15).

Calibration as for BENCH (kiris.experiments.bench_report.calibration_for): the C0
file pinned when a real run was taken (DR-20, DR-26), the identity for a fake one.
A C4 run's model takes its x-bar lines from the C2 runs before it in the same folder
(DR-34), each analysed with its own calibration.
"""

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiris import paths, placement
from kiris.convert import node_minus_ref
from kiris.experiments import l1_analysis, l1_c4, l1_model
from kiris.experiments.bench_analysis import KINK_LIMIT_MV, OFF_LIMIT_MV, OUT_OFF_V, SLOPE_LIMIT_PCT
from kiris.experiments.bench_report import calibration_for
from kiris.experiments.l1_analysis import GAIN_LIMIT_PCT, OFFSET_LIMIT_MV, C2Result
from kiris.experiments.l1_c4 import C4Result

RESULTS_C2 = paths.RESULTS_DIR / "C2"
RESULTS_C4 = paths.RESULTS_DIR / "C4"


def _parts() -> dict[str, float]:
    rows = placement.read(paths.PLACEMENT_CSV)
    return {r.position_id: float(r.measured_ohms) for r in rows if r.measured_ohms}


def analyse_c2(folder: Path) -> C2Result:
    """C2 for one run folder."""
    run, plan = l1_analysis.load(folder)
    cal, cal_name = calibration_for(folder)
    return l1_analysis.analyse_c2(run, plan, cal, cal_name, _parts())


def analyse_c4(folder: Path) -> C4Result:
    """C4 for one run folder, with the x-bar fits of the C2 runs before it."""
    run, plan = l1_analysis.load(folder)
    cal, cal_name = calibration_for(folder)
    c2 = [analyse_c2(f) for f in l1_analysis.c2_runs_before(folder)]
    model = l1_model.load(l1_analysis.fits_for(c2))
    if plan.neuron is None:
        raise ValueError(f"{folder.name}: plan.json names no neuron")
    hold = node_minus_ref(run.takes[0], run.layout, cal)[plan.neuron]
    found = l1_analysis.takes(run, plan, cal)
    hold_sd = float(np.std(hold, ddof=1) * 1e3)
    return l1_c4.analyse(found, plan, model, folder.name, cal_name, hold_sd)


def _write(summary: dict[str, object], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return path


def plot_c4(result: C4Result, path: Path) -> None:
    """h and model against the swept input, and the residuals."""
    pts = sorted(result.points, key=lambda p: p.x)
    x = [p.x for p in pts]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    top.plot(x, [p.h for p in pts], ".", label="measured h")
    top.plot(x, [p.model_h for p in pts], "-", lw=1, label="model (M4)")
    top.set_ylabel("h - ref (V)")
    top.set_title(f"{result.run_id}: {result.neuron} against {result.swept}")
    top.legend()
    bottom.plot(x, [p.residual_mv for p in pts], ".")
    bottom.axhline(0, color="grey", lw=0.5)
    bottom.set_xlabel(f"{result.swept} - ref (V)")
    bottom.set_ylabel("measured - model (mV)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_c4(result: C4Result, out: Path = RESULTS_C4) -> Path:
    """results/C4/<run>/summary.json and h.png."""
    folder = out / result.run_id
    summary = {
        **asdict(result),
        "slope_error_pct": result.slope_error_pct,
        "kink_diff_mv": result.kink_diff_mv,
        "off_diff_mv": result.off_diff_mv,
        "checks": result.checks,
    }
    path = _write(summary, folder)
    plot_c4(result, folder / "h.png")
    return path


def write_c2(result: C2Result, out: Path = RESULTS_C2) -> Path:
    """results/C2/<run>/summary.json."""
    fits = [
        {
            **asdict(f),
            "gain_error_pct": f.gain_error_pct,
            "gain_ok": f.gain_ok,
            "offset_ok": f.offset_ok,
        }
        for f in result.fits
    ]
    return _write({**asdict(result), "fits": fits}, out / result.run_id)


def _fmt(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def _ok(flag: bool) -> str:
    return "ok" if flag else "FAIL"


def report_c2(result: C2Result) -> str:
    """Console lines for a C2 run."""
    lines = [f"C2 {result.run_id} (C0: {result.calibration})"]
    for f in result.fits:
        lines.append(
            f"  {f.name}: gain {f.gain:+.5f} ({f.gain_error_pct:+.3f}%, limit {GAIN_LIMIT_PCT}%, "
            f"{_ok(f.gain_ok)}), offset {f.offset_mv:+.2f} mV (limit {OFFSET_LIMIT_MV}, "
            f"{_ok(f.offset_ok)}), parts {_fmt(f.parts_gain, '+.5f')}, rms {f.rms_mv:.3f} mV, "
            f"up-down {_fmt(f.up_down_max_mv, '.3f')} mV, {f.points} points"
        )
    lines += [f"  warning: {w}" for w in result.warnings]
    return "\n".join(lines)


def report_c4(result: C4Result) -> str:
    """Console lines for a C4 run."""
    c = result.checks
    lines = [
        f"C4 {result.run_id}: {result.neuron} against {result.swept}, rest {list(result.rest)} "
        f"(C0: {result.calibration}); Vos from (-) {result.vos_mv:+.3f} mV (DR-32)",
        f"  slope {_fmt(result.slope, '+.5f')} vs model {result.model_slope:+.5f}: "
        f"{_fmt(result.slope_error_pct, '+.3f')}% (limit {SLOPE_LIMIT_PCT}%, "
        f"{result.slope_points} points) {_ok(c['slope'])}",
        f"  kink {_fmt(result.kink_mv, '+.2f')} vs model {result.model_kink_mv:+.2f} mV: "
        f"{_fmt(result.kink_diff_mv, '+.2f')} mV (limit {KINK_LIMIT_MV}) {_ok(c['kink'])}",
        f"  off level {_fmt(result.off_level_mv, '+.3f')} mV, minus Vos "
        f"{_fmt(result.off_diff_mv, '+.3f')} mV (limit {OFF_LIMIT_MV}, {result.off_points} "
        f"points from {result.off_from_v} V below) {_ok(c['off_level'])}",
        f"  output when off {_fmt(result.out_off_v, '+.3f')} V (limits {OUT_OFF_V}) "
        f"{_ok(c['out_off'])}",
        f"  residual rms {result.rms_mv:.3f} mV; up-down {_fmt(result.up_down_max_mv, '.3f')} mV; "
        f"hold spread {result.hold_sd_mv:.3f} mV",
        "  x-bar from " + ", ".join(f"{k} {v}" for k, v in result.inverters.items()),
    ]
    if result.knee is not None:
        lines.append(f"  knee peak {result.knee.peak_mv:+.2f} mV at {result.knee.at_mv:+.1f} mV")
    if result.unmeasured:
        lines.append(f"  nominal, not measured: {', '.join(result.unmeasured)}")
    for o in result.others:
        lines.append(
            f"  {o.name} (reported, not judged): off {_fmt(o.vos_mv, '+.2f')} mV, "
            f"on rms {_fmt(o.rms_on_mv, '.2f')} mV over {o.on_points} points"
        )
    lines += [f"  warning: {w}" for w in result.warnings]
    return "\n".join(lines)


def run(folder: Path, experiment: str, out: Path = paths.RESULTS_DIR) -> str:
    """Analyse one C2 or C4 folder into `out`/<experiment>; return the report."""
    if experiment == "C2":
        c2 = analyse_c2(folder)
        write_c2(c2, out / "C2")
        return report_c2(c2)
    c4 = analyse_c4(folder)
    write_c4(c4, out / "C4")
    return report_c4(c4)
