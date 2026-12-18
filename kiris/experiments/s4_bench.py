"""S4 on the BENCH neuron (Q14 "repeat on BENCH", roadmap 1.5 and 5.2): analyses A-C.

A. DC sweep against the BENCH model and, point by point, against the 5.2 set
   (bench.json "5.2 set"; owner, 2026-12-12). Gate: the sharp kink.
B. Stability at the kink with stray capacitance on h and (-) (exploratory).
C. A tone rectified at the kink: the knee a tone alone would make (exploratory).

Nothing is fitted to the measurements (Q11): the netlist uses the measured parts and
the C1 Vos only.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kiris import calibration, ltspice, paths
from kiris.convert import FloatArray
from kiris.experiments import bench_analysis, bench_model, bench_report, s4_analysis
from kiris.experiments.bench import INPUTS
from kiris.experiments.bench_model import BenchModel
from kiris.experiments.s4_cases import (
    BENCH_H,
    BENCH_STAGE,
    SWEEP_NODE,
    bench_netlist,
    follower_netlist,
    pwl,
    trimmed_vos,
)
from kiris.spice import REF_NODE, minus_node, out_node

SWEEP_STEP_V = 0.5e-3
SWEEP_PAD_V = 0.02
STRAY_PF = (0.0, 10.0, 50.0)  # plan analysis B
HOLDS_MV = (-20.0, 0.0, 1.0, 0.0, -1.0, 0.0, 20.0, 0.0)  # V_lin - h_off at each hold
HOLD_S = 2e-3
TONE_OFFSETS_MV = tuple(float(v) for v in range(-60, 101, 10))
TONE_AMPS_MV = (1.6, 10.0, 35.0)  # 1.6 mV: the 91.65 Hz tone on the DACs (PROGRESS)
TONE_FREQS_HZ = (91.65, 10_000.0)
TONE_CYCLES = 4


def v(tr: ltspice.Traces, n: str) -> FloatArray:
    """Node n relative to ref."""
    return tr[f"V({n})"] - tr[f"V({REF_NODE})"]


@dataclass
class Trim:
    """The Vos parameter that makes the model's C1 offset equal the measured Vos."""

    target_mv: float
    intrinsic_mv: float
    param_mv: float
    check_mv: float  # the follower offset with the trimmed parameter


def trim(found: ltspice.Setup, folder: Path, model: BenchModel) -> Trim:
    """Measure the model's offset as a C1 follower, set Vos, and check it."""
    zero = ltspice.run(found, follower_netlist("C1 follower, Vos 0", 0.0).text(), folder, "c1")
    intrinsic = float(v(zero[0], "dut_o")[0])
    param = trimmed_vos(model.vos, intrinsic)
    net = follower_netlist("C1 follower, trimmed Vos", param)
    check = float(v(ltspice.run(found, net.text(), folder, "c1_trim")[0], "dut_o")[0])
    return Trim(model.vos * 1e3, intrinsic * 1e3, param * 1e3, check * 1e3)


@dataclass
class Sweep:
    """Analysis A for one 5.2 run."""

    run_id: str
    swept: str
    x: FloatArray  # swept input on the grid, V from ref
    h: FloatArray  # simulated
    out: FloatArray
    model_h: FloatArray
    model_v_lin: FloatArray
    kink_dev_mv: float  # max |sim - model| over the grid (gate)
    slope_err_pct: float  # simulated slope away from the kink against -Rf / R
    off_diff_mv: float  # simulated off level minus h_off
    out_off_v: float  # simulated op-amp output when off
    measured_out_off_v: float | None
    points_v_lin: FloatArray = field(default_factory=lambda: np.zeros(0))
    meas_minus_model_mv: FloatArray = field(default_factory=lambda: np.zeros(0))
    meas_minus_sim_mv: FloatArray = field(default_factory=lambda: np.zeros(0))
    sim_minus_model_mv: FloatArray = field(default_factory=lambda: np.zeros(0))
    # the op-amp output pin, measured minus simulated (NaN where the ADC clipped)
    out_meas_minus_sim_mv: FloatArray = field(default_factory=lambda: np.zeros(0))


def five_two_set(path: Path = bench_model.BENCH_FILE) -> list[str]:
    """The run IDs bench.json names as the 5.2 set."""
    return [str(r) for r in json.loads(path.read_text())["sweeps"]["5.2 set"]]


def sweep(
    found: ltspice.Setup, folder: Path, model: BenchModel, trimmed: Trim, run_folder: Path
) -> Sweep:
    """Simulate one 5.2 run's sweep at its rest inputs and compare point by point."""
    run, plan = bench_analysis.load(run_folder)
    cal, _ = bench_report.calibration_for(run_folder)
    pts = [p for p in bench_analysis.points(run, plan, model, cal) if not p.clipped]
    k = INPUTS.index(plan.swept)
    px = np.array([p.x for p in pts])
    rest = px.mean(axis=0)
    ohms = np.array([w.ratio for w in model.weights])
    x_eff = s4_analysis.equivalent_swept_x(px, rest, k, ohms)
    lo, hi = np.min(x_eff) - SWEEP_PAD_V, np.max(x_eff) + SWEEP_PAD_V
    exprs = [f"V({SWEEP_NODE})" if j == k else f"{rest[j]:.9g}" for j in range(len(INPUTS))]
    case = bench_netlist(model, exprs, trimmed.param_mv * 1e-3, f"BENCH sweep {run_folder.name}")
    case.net.voltage(SWEEP_NODE, SWEEP_NODE, "0")
    case.net.directives.append(f".dc V{SWEEP_NODE} {lo:.6f} {hi:.6f} {SWEEP_STEP_V:g}")
    tr = ltspice.run(found, case.net.text(), folder, f"sweep_{plan.swept}")[0]
    xs, h, out = v(tr, plan.swept), v(tr, BENCH_H), v(tr, out_node(BENCH_STAGE))
    grid = np.tile(rest, (len(xs), 1))
    grid[:, k] = xs
    model_h, model_v = model.h(grid), model.v_lin(grid)
    far = model_v - model.h_off >= bench_analysis.SLOPE_FIT_FROM_V
    off = model_v < model.h_off - bench_analysis.MARGIN_V
    slope = float(np.polyfit(xs[far], h[far], 1)[0])
    sim_at = np.interp(x_eff, xs, h)
    out_at = np.interp(x_eff, xs, out)
    meas_out = np.array([np.nan if p.out is None else p.out for p in pts])
    meas = np.array([p.h for p in pts])
    outs = [p.out for p in pts if p.region == "off" and p.out is not None]
    return Sweep(
        run_id=run_folder.name,
        swept=plan.swept,
        x=xs,
        h=h,
        out=out,
        model_h=model_h,
        model_v_lin=model_v,
        kink_dev_mv=s4_analysis.max_abs_mv(h, model_h),
        slope_err_pct=(slope / model.slope(k) - 1) * 100,
        off_diff_mv=float((h[off].mean() - model.h_off) * 1e3),
        out_off_v=float(out[off].mean()),
        measured_out_off_v=float(np.mean(outs)) if outs else None,
        points_v_lin=np.array([p.model_v_lin for p in pts]) - model.h_off,
        meas_minus_model_mv=np.array([p.residual_mv for p in pts]),
        meas_minus_sim_mv=(meas - sim_at) * 1e3,
        sim_minus_model_mv=(sim_at - np.array([p.model_h for p in pts])) * 1e3,
        out_meas_minus_sim_mv=(meas_out - out_at) * 1e3,
    )


def kink_x(model: BenchModel) -> tuple[float, float]:
    """x1 at the kink with x2 = x3 = 0, and dV_lin / dx1."""
    return model.kink(0, np.zeros(3)), model.slope(0)


@dataclass
class Stability:
    """Analysis B for one stray capacitance: at each hold, h's ripple and its offset."""

    pf: float
    holds_mv: tuple[float, ...]
    ripple_mv: list[float]  # peak to peak over the last half of each hold
    error_mv: list[float]  # mean h minus the model over the same window
    settle_us: list[float]  # from the step until h stays within 0.1 mV of that mean
    overshoot_mv: list[float]  # largest excursion past that mean, in the step's direction


def stability(
    found: ltspice.Setup, folder: Path, model: BenchModel, trimmed: Trim
) -> list[Stability]:
    """Holds around the kink with stray capacitance on h and on (-)."""
    x0, slope = kink_x(model)
    times, values = [], []
    for i, mv in enumerate(HOLDS_MV):
        x = x0 + mv * 1e-3 / slope
        times += [i * HOLD_S + (1e-6 if i else 0.0), (i + 1) * HOLD_S]
        values += [x, x]
    found_all = []
    for pf in STRAY_PF:
        case = bench_netlist(model, ["V(st)", "0", "0"], trimmed.param_mv * 1e-3, f"BENCH {pf} pF")
        case.net.voltage("st", "st", pwl(times, values))
        if pf:
            case.net.capacitor("stray_h", BENCH_H, "0", pf * 1e-12)
            case.net.capacitor("stray_n", minus_node(BENCH_STAGE), "0", pf * 1e-12)
        case.net.directives.append(f".tran 0 {len(HOLDS_MV) * HOLD_S:g} 0 0.5u")
        tr = ltspice.run(found, case.net.text(), folder, f"stab_{pf:g}pf")[0]
        t, h = tr["time"], v(tr, BENCH_H)
        ripple, error, settle, over = [], [], [], []
        for i, mv in enumerate(HOLDS_MV):
            start, t0, t1 = i * HOLD_S, (i + 0.5) * HOLD_S, (i + 1) * HOLD_S
            expect = max(model.h_off + mv * 1e-3, model.h_off)
            final = s4_analysis.time_mean(t, h, t0, t1)
            ripple.append(s4_analysis.peak_to_peak_mv(t, h, t0, t1))
            error.append((final - expect) * 1e3)
            tol = s4_analysis.SETTLE_TOL_MV * 1e-3
            settle.append(s4_analysis.settle_time(t, h, start, t1, tol, final) * 1e6)
            rise = mv > (HOLDS_MV[i - 1] if i else mv)
            over.append(s4_analysis.overshoot_mv(t, h, start, t1, final, rise) if i else 0.0)
        found_all.append(Stability(pf, HOLDS_MV, ripple, error, settle, over))
    return found_all


@dataclass
class Tone:
    """Analysis C for one tone: mean h minus the DC model at each offset from the kink."""

    freq_hz: float
    amp_mv: float
    offsets_mv: tuple[float, ...]
    excess_mv: list[float]
    ideal_mv: list[float]  # an ideal rectifier's excess for the same tone


def tones(found: ltspice.Setup, folder: Path, model: BenchModel, trimmed: Trim) -> list[Tone]:
    """A sine on x1 at offsets around the kink, for each amplitude and frequency."""
    x0, slope = kink_x(model)
    offs = np.array(TONE_OFFSETS_MV) * 1e-3
    out = []
    for f in TONE_FREQS_HZ:
        for amp in TONE_AMPS_MV:
            a_x = amp * 1e-3 / abs(slope)
            expr = f"{x0:.9g}+off/({slope:.9g})+{a_x:.9g}*sin(2*pi*{f:g}*time)"
            name = f"tone_{f:g}hz_{amp:g}mv".replace(".", "p")
            case = bench_netlist(model, [expr, "0", "0"], trimmed.param_mv * 1e-3, name)
            period = 1 / f
            case.net.directives += [
                ".param off=0",
                ".step param off list " + " ".join(f"{o:.6g}" for o in offs),
                f".tran 0 {TONE_CYCLES * period:.9g} 0 {period / 400:.9g}",
            ]
            steps = ltspice.run(found, case.net.text(), folder, name)
            t1 = TONE_CYCLES * period
            means = [
                s4_analysis.time_mean(s["time"], v(s, BENCH_H), t1 - 2 * period, t1) for s in steps
            ]
            dc = np.maximum(model.h_off + offs, model.h_off)
            ideal = s4_analysis.ideal_rectified_mean(model.h_off + offs, amp * 1e-3, model.h_off)
            out.append(
                Tone(
                    f,
                    amp,
                    TONE_OFFSETS_MV,
                    [float(e) for e in (np.array(means) - dc) * 1e3],
                    [float(e) for e in (ideal - dc) * 1e3],
                )
            )
    return out


@dataclass
class BenchResults:
    """Everything S4 found on the BENCH neuron."""

    trim: Trim
    sweeps: list[Sweep]
    stability: list[Stability]
    tones: list[Tone]
    h_off_mv: float


def run_all(found: ltspice.Setup, folder: Path, raw: Path = paths.RAW_DIR) -> BenchResults:
    """Analyses A-C on the BENCH model from bench.json and the C0 calibration."""
    first = five_two_set()[0]  # the model as it stood for the 5.2 set (dated Vos history)
    model = bench_model.load(
        calibration.load_c0(bench_model.model_calibration(run_id=first)), run_id=first
    )
    trimmed = trim(found, folder, model)
    sweeps = [sweep(found, folder, model, trimmed, raw / r) for r in five_two_set()]
    return BenchResults(
        trimmed,
        sweeps,
        stability(found, folder, model, trimmed),
        tones(found, folder, model, trimmed),
        model.h_off * 1e3,
    )
