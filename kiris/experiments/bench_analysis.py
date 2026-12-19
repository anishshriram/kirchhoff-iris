"""BENCH sweep analysis: the measured neuron against the model (roadmap 5.2).

Every fitted take is averaged after C0 (Q11) and taken relative to ref (Q3): by
subtracting the ref channel (se3), or as read differentially (diff4, DR-29). The
model (kiris.experiments.bench_model) is driven by the measured inputs, so nothing
is fitted to the sweep (Q11). Points whose model V_lin is more than MARGIN_V from
h_off are "on" or "off"; those in between are near the kink and only enter the
residuals. Roadmap 5.2 checks:

- slope: a line fit of h against the swept input over the points whose model V_lin
  is at least SLOPE_FIT_FROM_V above h_off (DR-18: away from the soft knee), within
  SLOPE_LIMIT_PCT of -Rf / R from the jig. h is first corrected by the unswept
  inputs' measured contribution (DR-31), so their drift against ref stays out of it;
- off level: h - ref over the points whose model V_lin is at least OFF_FROM_V below
  h_off (DR-20: away from the knee), within OFF_LIMIT_MV of Vos (DR-12);
- kink: where a line fitted to the on points meets the mean of every off point,
  against the model's kink, within KINK_LIMIT_MV. The line is fitted to the same
  corrected h as the slope and taken back to h at the unswept inputs' mean (DR-31);
- op-amp output when off: OUT_OFF_V below ref, over the same points.

The knee (owner, 2026-12-12: reported, not modelled) is the measured rounding of
the kink: the largest residual within KNEE_WINDOW_V of it, where that lies, and
the run of points around it whose residual stays above KNEE_THRESHOLD_MV. It is
an unexplained effect under Q11, left for S4 to explain.

A reading at the top of the ADC range (code 32767, 4.096 V) is clipped: listed,
never fitted.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from kiris import runs
from kiris.convert import Calibration, FloatArray, node_minus_ref
from kiris.experiments.bench import INPUTS, Plan
from kiris.experiments.bench_model import BenchModel
from kiris.rawdata import IncompleteRunError, MeasRun, RawDataError, load_meas_run, read_metadata

MARGIN_V = 0.030  # on/off: model V_lin this far from h_off (the real knee is soft)
SLOPE_LIMIT_PCT = 0.2  # roadmap 5.2
KINK_LIMIT_MV = 5.0  # roadmap 5.2 "a few mV"; owner, 2026-12-12: 5 mV
SLOPE_FIT_FROM_V = 0.2  # DR-18: the slope is fitted at least this far above the kink
OFF_FROM_V = 0.2  # DR-20: the off level is averaged at least this far below the kink
OFF_LIMIT_MV = 1.0  # roadmap 5.2 "off state h = ref + Vos"; owner, 2026-12-12: 1 mV
KNEE_WINDOW_V = 0.1
KNEE_THRESHOLD_MV = 1.0
FAR_V = 0.2  # residuals split at this distance from the kink
OUT_OFF_V = (-0.6, -0.4)  # roadmap 5.2: op-amp output 0.4-0.6 V below ref when off
CLIP_CODE = 32767  # GAIN_ONE full scale (Q10)
PROJECT_RMS_MV = 5.0  # Q1 goal, for context
NODES = ("h", "out", "div")


@dataclass(frozen=True)
class Point:
    """One fitted take, relative to ref (V), with its model prediction."""

    code: int
    direction: str  # "up" or "down"
    x: tuple[float, float, float]
    h: float
    out: float | None  # None when clipped
    div: float
    h_sd_mv: float  # per-round spread of h - ref
    model_h: float
    model_v_lin: float
    region: str  # "on", "off" or "kink"
    clipped: bool  # an input or h at full scale: never fitted

    @property
    def residual_mv(self) -> float:
        """Measured minus model h, in mV."""
        return (self.h - self.model_h) * 1e3


class Residual(Protocol):
    """A point the knee search can use: its model V_lin and its residual."""

    @property
    def model_v_lin(self) -> float:
        """Model V_lin (V from ref)."""
        ...

    @property
    def residual_mv(self) -> float:
        """Measured minus model h, in mV."""
        ...


@dataclass(frozen=True)
class Knee:
    """The measured rounding of the kink, in mV (V_lin - h_off positions from the model)."""

    peak_mv: float
    at_mv: float
    from_mv: float
    to_mv: float


def knee(pts: Sequence[Residual], h_off: float) -> Knee | None:
    """Largest residual near the kink, and the run of points around it above threshold."""
    ordered = sorted(pts, key=lambda p: p.model_v_lin)
    d = [(p.model_v_lin - h_off) * 1e3 for p in ordered]
    near = [i for i, v in enumerate(d) if abs(v) <= KNEE_WINDOW_V * 1e3]
    if not near:
        return None
    peak = max(near, key=lambda i: ordered[i].residual_mv)
    lo = hi = peak
    while lo > 0 and ordered[lo - 1].residual_mv > KNEE_THRESHOLD_MV:
        lo -= 1
    while hi < len(ordered) - 1 and ordered[hi + 1].residual_mv > KNEE_THRESHOLD_MV:
        hi += 1
    return Knee(ordered[peak].residual_mv, d[peak], d[lo], d[hi])


def _slope_fit(pts: list[Point], k: int, model: BenchModel) -> tuple[float, float] | None:
    """DR-31: fit h + sum over unswept j of (Rf/R_j) x_j against the swept input.

    The unswept inputs sit at rest but are measured (Q8); when ref drifts against the
    DACs they move, and an uncorrected fit would put that drift into the slope.
    """
    if len(pts) < 3:
        return None
    unswept = [j for j in range(len(INPUTS)) if j != k]
    h = [p.h - sum(model.slope(j) * p.x[j] for j in unswept) for p in pts]
    slope, intercept = np.polyfit([p.x[k] for p in pts], h, 1)
    return float(slope), float(intercept)


def _kink(
    on: list[Point], near_off: float, others: FloatArray, k: int, model: BenchModel
) -> float | None:
    """Where the corrected on line, back in h at `others`, meets the off level (DR-31).

    DR-18 item 4: the kink is unchanged, so the line still starts at MARGIN_V.
    """
    line = _slope_fit(on, k, model)
    if line is None:
        return None
    at_others = line[1] + sum(model.slope(j) * others[j] for j in range(len(INPUTS)) if j != k)
    return float((near_off - at_others) / line[0])


def _fit(pts: list[Point], k: int) -> tuple[float, float] | None:
    if len(pts) < 3:
        return None
    slope, intercept = np.polyfit([p.x[k] for p in pts], [p.h for p in pts], 1)
    return float(slope), float(intercept)


@dataclass(frozen=True)
class BenchResult:
    """Everything the BENCH report quotes."""

    run_id: str
    swept: str
    calibration: str
    model: dict[str, object]
    points: list[Point]
    slope: float | None
    model_slope: float
    slope_error_pct: float | None
    slope_ok: bool
    slope_from_margin_pct: float | None  # the fit from MARGIN_V, before DR-18
    off_from_margin_mv: float | None  # off level over every off point, before DR-20
    off_level_mv: float | None
    model_off_mv: float
    off_diff_mv: float | None
    off_ok: bool
    knee: Knee | None
    kink_mv: float | None
    model_kink_mv: float
    kink_diff_mv: float | None
    kink_ok: bool
    out_off_v: float | None
    out_off_ok: bool
    rms_mv: float
    max_abs_mv: float
    rms_on_off_mv: float
    rms_near_mv: float  # within FAR_V of the kink
    rms_far_on_mv: float
    rms_far_off_mv: float
    up_down_max_mv: float | None
    hold_sd_mv: dict[str, float]
    clipped: list[int]
    slow: int
    warnings: list[str] = field(default_factory=list)


def _region(v_lin: float, h_off: float) -> str:
    if v_lin > h_off + MARGIN_V:
        return "on"
    return "off" if v_lin < h_off - MARGIN_V else "kink"


def points(run: MeasRun, plan: Plan, model: BenchModel, cal: Calibration) -> list[Point]:
    """Every fitted take as a Point (C0 applied, relative to ref)."""
    col = plan.nodes
    index = run.layout.index
    n_up = len(plan.codes)
    found: list[Point] = []
    for i, code in enumerate(plan.sequence):
        take = plan.fitted_take(i)
        if take > len(run.takes):
            break
        codes = run.takes[take - 1]
        rel = node_minus_ref(codes, run.layout, cal)
        watched = [index(col[k]) for k in (*INPUTS, "h")]
        clipped = bool((codes[:, watched] >= CLIP_CODE).any())
        out_clipped = bool((codes[:, index(col["out"])] >= CLIP_CODE).any())
        x = np.array([rel[col[k]].mean() for k in INPUTS])
        v_lin = float(model.v_lin(x)[0])
        found.append(
            Point(
                code=code,
                direction="up" if i < n_up else "down",
                x=(float(x[0]), float(x[1]), float(x[2])),
                h=float(rel[col["h"]].mean()),
                out=None if out_clipped else float(rel[col["out"]].mean()),
                div=float(rel[col["div"]].mean()),
                h_sd_mv=float(rel[col["h"]].std(ddof=1) * 1e3),
                model_h=float(model.h(x)[0]),
                model_v_lin=v_lin,
                region=_region(v_lin, model.h_off),
                clipped=clipped,
            )
        )
    return found


def _rms(values: FloatArray) -> float:
    return float(np.sqrt(np.mean(values**2))) if len(values) else float("nan")


def _up_down(pts: list[Point]) -> float | None:
    up = {p.code: p.h for p in pts if p.direction == "up" and not p.clipped}
    diffs = [abs(p.h - up[p.code]) * 1e3 for p in pts if p.direction == "down" and p.code in up]
    return max(diffs) if diffs else None


def analyse(
    run: MeasRun, plan: Plan, model: BenchModel, cal: Calibration, cal_name: str
) -> BenchResult:
    """The roadmap 5.2 comparison for one sweep."""
    k = INPUTS.index(plan.swept)
    pts = points(run, plan, model, cal)
    warnings: list[str] = []
    usable = [p for p in pts if not p.clipped]
    on = [p for p in usable if p.region == "on"]
    off = [p for p in usable if p.region == "off"]
    line = _slope_fit(on, k, model)  # from MARGIN_V, corrected (DR-31): the kink's on line
    far = [p for p in on if p.model_v_lin - model.h_off >= SLOPE_FIT_FROM_V]
    fit = _slope_fit(far, k, model)
    if fit is None:
        warnings.append(f"only {len(far)} points {SLOPE_FIT_FROM_V} V above the kink: no slope")
    slope = None if fit is None else fit[0]
    off_far = [p for p in off if model.h_off - p.model_v_lin >= OFF_FROM_V]
    off_level = float(np.mean([p.h for p in off_far])) if off_far else None
    if not off_far:
        warnings.append(f"no points {OFF_FROM_V} V below the kink: no off level")
    near_off = float(np.mean([p.h for p in off])) if off else None
    outs = [p.out for p in off_far if p.out is not None]
    out_off = float(np.mean(outs)) if outs else None
    others = np.mean([p.x for p in pts], axis=0) if pts else np.zeros(3)
    model_kink = model.kink(k, others)
    kink = None if near_off is None else _kink(on, near_off, others, k, model)
    residuals = np.array([p.residual_mv for p in usable])
    on_off = np.array([p.residual_mv for p in on + off])
    model_slope = model.slope(k)
    slope_error = None if slope is None else (slope / model_slope - 1) * 100
    off_diff = None if off_level is None else (off_level - model.h_off) * 1e3

    def rms_where(test: Callable[[float], bool]) -> float:
        return _rms(np.array([p.residual_mv for p in usable if test(p.model_v_lin - model.h_off)]))

    if len(pts) < len(plan.sequence):
        warnings.append(f"{len(pts)} of {len(plan.sequence)} points measured")
    hold = node_minus_ref(run.takes[0], run.layout, cal)
    hold_sd = {name: float(hold[plan.nodes[name]].std(ddof=1) * 1e3) for name in NODES}
    hold_sd["ref"] = float(hold["ref"].std(ddof=1) * 1e3)
    return BenchResult(
        run_id=run.folder.name,
        swept=plan.swept,
        calibration=cal_name,
        model={
            "rf": model.rf.run_id,
            "weights": [w.run_id for w in model.weights],
            "rf_over_r": [model.rf.ratio / w.ratio for w in model.weights],
            "vos_mv": model.vos * 1e3,
            "vos_run": model.vos_run,
        },
        points=pts,
        slope=slope,
        model_slope=model_slope,
        slope_error_pct=slope_error,
        slope_ok=slope_error is not None and abs(slope_error) <= SLOPE_LIMIT_PCT,
        slope_from_margin_pct=None if line is None else (line[0] / model_slope - 1) * 100,
        off_from_margin_mv=None if near_off is None else (near_off - model.h_off) * 1e3,
        off_level_mv=None if off_level is None else off_level * 1e3,
        model_off_mv=model.h_off * 1e3,
        off_diff_mv=off_diff,
        off_ok=off_diff is not None and abs(off_diff) <= OFF_LIMIT_MV,
        knee=knee(usable, model.h_off),
        kink_mv=None if kink is None else kink * 1e3,
        model_kink_mv=model_kink * 1e3,
        kink_diff_mv=None if kink is None else (kink - model_kink) * 1e3,
        kink_ok=kink is not None and abs(kink - model_kink) * 1e3 <= KINK_LIMIT_MV,
        out_off_v=out_off,
        out_off_ok=out_off is not None and OUT_OFF_V[0] <= out_off <= OUT_OFF_V[1],
        rms_mv=_rms(residuals),
        max_abs_mv=float(np.max(np.abs(residuals))) if len(residuals) else float("nan"),
        rms_on_off_mv=_rms(on_off),
        rms_near_mv=rms_where(lambda d: abs(d) < FAR_V),
        rms_far_on_mv=rms_where(lambda d: d >= FAR_V),
        rms_far_off_mv=rms_where(lambda d: d <= -FAR_V),
        up_down_max_mv=_up_down(pts),
        hold_sd_mv=hold_sd,
        clipped=[p.code for p in pts if p.clipped or p.out is None],
        slow=run.slow,
        warnings=warnings,
    )


def load(folder: Path) -> tuple[MeasRun, Plan]:
    """A BENCH run folder: meas.csv and plan.json, cross-checked against the log."""
    meta = read_metadata(folder)
    if runs.stopped_early(meta) and not (folder / "meas.csv").is_file():
        raise IncompleteRunError(f"{folder.name}: stopped before any take")
    run = load_meas_run(folder, frozenset({"se3", "diff4"}))
    plan = Plan.from_json((folder / "plan.json").read_text())
    if plan.adc != run.layout.name:
        raise RawDataError(f"{folder.name}: plan.json is {plan.adc}, the run is {run.layout.name}")
    return run, plan
