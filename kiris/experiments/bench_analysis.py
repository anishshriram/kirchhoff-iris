"""BENCH sweep analysis: the measured neuron against the model (roadmap 5.2).

Every fitted take is averaged after C0 (Q11) and taken relative to ref (Q3). The
model (kiris.experiments.bench_model) is driven by the measured inputs, so nothing
is fitted to the sweep (Q11). Points whose model V_lin is more than MARGIN_V from
h_off are "on" or "off"; those in between are near the kink and only enter the
residuals. Roadmap 5.2 checks:

- slope: a line fit of h against the swept input over the on points, within
  SLOPE_LIMIT_PCT of -Rf / R from the jig;
- off level: h - ref over the off points against Vos (DR-12), reported;
- kink: where the fitted on line meets the measured off level, against the
  model's kink, within KINK_LIMIT_MV;
- op-amp output when off: OUT_OFF_V below ref.

A reading at the top of the ADC range (code 32767, 4.096 V) is clipped: listed,
never fitted.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kiris import runs
from kiris.convert import Calibration, FloatArray, calibrated_volts
from kiris.experiments.bench import CHANNELS, INPUTS, Plan
from kiris.experiments.bench_model import BenchModel
from kiris.rawdata import IncompleteRunError, MeasRun, load_meas_run, read_metadata

MARGIN_V = 0.030  # on/off: model V_lin this far from h_off (the real knee is soft)
SLOPE_LIMIT_PCT = 0.2  # roadmap 5.2
KINK_LIMIT_MV = 5.0  # roadmap 5.2 "a few mV"; owner, 2026-12-12: 5 mV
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
    off_level_mv: float | None
    model_off_mv: float
    kink_mv: float | None
    model_kink_mv: float
    kink_diff_mv: float | None
    kink_ok: bool
    out_off_v: float | None
    out_off_ok: bool
    rms_mv: float
    max_abs_mv: float
    rms_on_off_mv: float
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
    xs = [CHANNELS[k] for k in INPUTS]
    ref = CHANNELS["ref"]
    n_up = len(plan.codes)
    found: list[Point] = []
    for i, code in enumerate(plan.sequence):
        take = plan.fitted_take(i)
        if take > len(run.takes):
            break
        codes = run.takes[take - 1]
        rel = calibrated_volts(codes, cal)
        rel = rel - rel[:, ref : ref + 1]
        clipped = bool((codes[:, [*xs, CHANNELS["h"]]] >= CLIP_CODE).any())
        out_clipped = bool((codes[:, CHANNELS["out"]] >= CLIP_CODE).any())
        x = rel[:, xs].mean(axis=0)
        v_lin = float(model.v_lin(x)[0])
        found.append(
            Point(
                code=code,
                direction="up" if i < n_up else "down",
                x=(float(x[0]), float(x[1]), float(x[2])),
                h=float(rel[:, CHANNELS["h"]].mean()),
                out=None if out_clipped else float(rel[:, CHANNELS["out"]].mean()),
                div=float(rel[:, CHANNELS["div"]].mean()),
                h_sd_mv=float(rel[:, CHANNELS["h"]].std(ddof=1) * 1e3),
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
    slope = intercept = None
    if len(on) >= 3:
        slope, intercept = (
            float(v) for v in np.polyfit([p.x[k] for p in on], [p.h for p in on], 1)
        )
    else:
        warnings.append(f"only {len(on)} on points: no slope fit")
    off_level = float(np.mean([p.h for p in off])) if off else None
    if not off:
        warnings.append("no off points")
    outs = [p.out for p in off if p.out is not None]
    out_off = float(np.mean(outs)) if outs else None
    others = np.mean([p.x for p in pts], axis=0) if pts else np.zeros(3)
    model_kink = model.kink(k, others)
    kink = None
    if slope is not None and intercept is not None and off_level is not None:
        kink = (off_level - intercept) / slope
    residuals = np.array([p.residual_mv for p in usable])
    on_off = np.array([p.residual_mv for p in on + off])
    model_slope = model.slope(k)
    slope_error = None if slope is None else (slope / model_slope - 1) * 100
    if len(pts) < len(plan.sequence):
        warnings.append(f"{len(pts)} of {len(plan.sequence)} points measured")
    hold = calibrated_volts(run.takes[0], cal)
    hold_rel = hold - hold[:, CHANNELS["ref"] : CHANNELS["ref"] + 1]
    hold_sd = {name: float(hold_rel[:, CHANNELS[name]].std(ddof=1) * 1e3) for name in NODES}
    hold_sd["ref"] = float(hold[:, CHANNELS["ref"]].std(ddof=1) * 1e3)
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
        off_level_mv=None if off_level is None else off_level * 1e3,
        model_off_mv=model.h_off * 1e3,
        kink_mv=None if kink is None else kink * 1e3,
        model_kink_mv=model_kink * 1e3,
        kink_diff_mv=None if kink is None else (kink - model_kink) * 1e3,
        kink_ok=kink is not None and abs(kink - model_kink) * 1e3 <= KINK_LIMIT_MV,
        out_off_v=out_off,
        out_off_ok=out_off is not None and OUT_OFF_V[0] <= out_off <= OUT_OFF_V[1],
        rms_mv=_rms(residuals),
        max_abs_mv=float(np.max(np.abs(residuals))) if len(residuals) else float("nan"),
        rms_on_off_mv=_rms(on_off),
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
    return load_meas_run(folder), Plan.from_json((folder / "plan.json").read_text())
