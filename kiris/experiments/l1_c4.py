"""C4: one hidden neuron's ReLU sweep against the measured L1 model (roadmap 6.8, DR-34).

The swept neuron's Vos is its (-) node as read in the same sweep (DR-32,
`bench_model.minus_vos`). The model (kiris.experiments.l1_model) is driven by the
measured inputs and ref, with x-bar from the C2 fits, so nothing is fitted to the
sweep (Q11). Checks, with BENCH's point selections (kiris.experiments.bench_analysis):

- slope: h against the swept input over points with model V_lin at least
  SLOPE_FIT_FROM_V above h_off (DR-18), within SLOPE_LIMIT_PCT of the model's slope.
  h is first corrected by the model's change from every unswept line (inputs, their
  x-bar lines and ref through the bias) away from its mean (DR-31, through the
  inverters too);
- kink: where the corrected on line meets the mean off level, within KINK_LIMIT_MV
  of the model's kink (DR-34: 5 mV, in swept-input volts as for BENCH);
- off level: h over points at least OFF_FROM_V below the kink (DR-20; h3 from 0.15 V,
  DR-35, `off_from_v`), within OFF_LIMIT_MV of the (-) node Vos;
- op-amp output when off: within OUT_OFF_V, if its lead was on a y channel.

The other three neurons are reported, not judged (DR-34): their Vos isn't read, so
each one's is estimated from its own off points (or taken as 0 if it never turns off).
"""

from dataclasses import dataclass, field

import numpy as np

from kiris.experiments.bench_analysis import (
    KINK_LIMIT_MV,
    MARGIN_V,
    OFF_FROM_V,
    OFF_LIMIT_MV,
    OUT_OFF_V,
    SLOPE_FIT_FROM_V,
    SLOPE_LIMIT_PCT,
    Knee,
    knee,
)
from kiris.experiments.bench_model import minus_vos
from kiris.experiments.l1_analysis import Take
from kiris.experiments.l1_model import L1Model
from kiris.experiments.l1_plan import Plan
from kiris.network import HIDDEN_NAMES, INPUT_NAMES

MIN_FIT_POINTS = 3
# DR-35: within Q3's +-1 V inputs h3 reaches only 0.23 V below its kink, so its off
# level starts 0.15 V below it; every other neuron keeps DR-20's 0.2 V.
OFF_FROM_V_FOR = {"h3": 0.15}


def off_from_v(neuron: str) -> float:
    """How far below the kink `neuron`'s off level starts (V): DR-20, or DR-35 for h3."""
    return OFF_FROM_V_FOR.get(neuron, OFF_FROM_V)


@dataclass(frozen=True)
class C4Point:
    """One fitted take of the swept neuron, with its model prediction."""

    code: int
    direction: str
    x: float  # the swept input, V from ref
    h: float
    h_corrected: float  # DR-31: unswept lines held at their means
    out: float | None
    model_v_lin: float
    model_h: float
    region: str  # "on", "off" or "kink"
    clipped: bool

    @property
    def residual_mv(self) -> float:
        """Measured minus model h, in mV."""
        return (self.h - self.model_h) * 1e3


@dataclass(frozen=True)
class OtherNeuron:
    """A neuron that isn't the swept one: reported, not judged (DR-34)."""

    name: str
    vos_mv: float | None  # mean h over its far-off points; None if none
    on_points: int
    rms_on_mv: float | None  # over its far-on points, with that Vos (or 0)


@dataclass(frozen=True)
class C4Result:
    """Everything the C4 report quotes."""

    run_id: str
    neuron: str
    swept: str
    rest: tuple[int, int, int, int]
    calibration: str
    vos_mv: float
    inverters: dict[str, str]  # x-bar line -> C2 run or "parts"
    unmeasured: tuple[str, ...]  # the neuron's positions still at nominal
    points: list[C4Point]
    slope: float | None
    model_slope: float
    slope_points: int
    off_level_mv: float | None  # h - ref over the far-off points
    off_points: int
    off_from_v: float  # where the off points start below the kink (DR-20, DR-35)
    kink_mv: float | None
    model_kink_mv: float
    out_off_v: float | None
    knee: Knee | None
    rms_mv: float
    up_down_max_mv: float | None
    others: list[OtherNeuron]
    hold_sd_mv: float  # the swept neuron's h over the DR-30 hold, per round
    warnings: list[str] = field(default_factory=list)

    @property
    def slope_error_pct(self) -> float | None:
        """Measured against model slope, in %."""
        return None if self.slope is None else (self.slope / self.model_slope - 1) * 100

    @property
    def kink_diff_mv(self) -> float | None:
        """Measured minus model kink, in mV of the swept input."""
        return None if self.kink_mv is None else self.kink_mv - self.model_kink_mv

    @property
    def off_diff_mv(self) -> float | None:
        """Off level minus the (-) node Vos, in mV."""
        return None if self.off_level_mv is None else self.off_level_mv - self.vos_mv

    @property
    def checks(self) -> dict[str, bool]:
        """Each DR-34 check; out_off only if the output was read."""
        e, k, o = self.slope_error_pct, self.kink_diff_mv, self.off_diff_mv
        found = {
            "slope": e is not None and abs(e) <= SLOPE_LIMIT_PCT,
            "kink": k is not None and abs(k) <= KINK_LIMIT_MV,
            "off_level": o is not None and abs(o) <= OFF_LIMIT_MV,
        }
        out = self.out_off_v
        found["out_off"] = out is not None and OUT_OFF_V[0] <= out <= OUT_OFF_V[1]
        return found


def _region(v_lin: float, h_off: float) -> str:
    if v_lin > h_off + MARGIN_V:
        return "on"
    return "off" if v_lin < h_off - MARGIN_V else "kink"


def _rms(values: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values else float("nan")


def _line(pts: list[C4Point]) -> tuple[float, float] | None:
    if len(pts) < MIN_FIT_POINTS:
        return None
    slope, intercept = np.polyfit([p.x for p in pts], [p.h_corrected for p in pts], 1)
    return float(slope), float(intercept)


def _others(found: list[Take], model: L1Model, swept: str) -> list[OtherNeuron]:
    x = np.array([t.x for t in found])
    ref = np.array([t.ref for t in found])
    result = []
    for j, name in enumerate(HIDDEN_NAMES):
        if name == swept:
            continue
        h = np.array([t.h[j] for t in found])
        v0 = model.v_lin(name, x, ref, 0.0)
        far_off = v0 <= -off_from_v(name)
        vos = float(h[far_off].mean()) if far_off.any() else None
        v = model.v_lin(name, x, ref, vos or 0.0)
        far_on = v - (vos or 0.0) >= SLOPE_FIT_FROM_V
        residual = ((h - np.maximum(v, vos or 0.0)) * 1e3)[far_on]
        result.append(
            OtherNeuron(
                name,
                None if vos is None else vos * 1e3,
                int(far_on.sum()),
                _rms(residual.tolist()) if far_on.any() else None,
            )
        )
    return result


def analyse(
    found: list[Take], plan: Plan, model: L1Model, run_id: str, cal_name: str, hold_sd: float
) -> C4Result:
    """DR-34's checks for the swept neuron; `found` from l1_analysis.takes."""
    if plan.neuron is None:
        raise ValueError("not a C4 plan")
    neuron, swept = plan.neuron, plan.swept[0]
    j, k = HIDDEN_NAMES.index(neuron), INPUT_NAMES.index(swept)
    warnings: list[str] = []
    minus = f"{neuron}.minus"
    vos = minus_vos(np.array([t.h[j] for t in found]), np.array([t.probes[minus] for t in found]))
    x = np.array([t.x for t in found])
    ref = np.array([t.ref for t in found])
    v_lin = model.v_lin(neuron, x, ref, vos)
    # DR-31: hold every unswept line at its mean; what is left is h against the swept input.
    held = np.tile(x.mean(axis=0), (len(found), 1))
    held[:, k] = x[:, k]
    drift = v_lin - model.v_lin(neuron, held, np.full(len(found), ref.mean()), vos)
    out_node = f"{neuron}.out"
    pts = [
        C4Point(
            code=t.code,
            direction=t.direction,
            x=t.x[k],
            h=t.h[j],
            h_corrected=t.h[j] - float(drift[i]),
            out=t.probes.get(out_node) if out_node not in t.clipped else None,
            model_v_lin=float(v_lin[i]),
            model_h=max(float(v_lin[i]), vos),
            region=_region(float(v_lin[i]), vos),
            clipped=bool(t.clipped & {swept, neuron, minus}),
        )
        for i, t in enumerate(found)
    ]
    usable = [p for p in pts if not p.clipped]
    on = [p for p in usable if p.region == "on"]
    off = [p for p in usable if p.region == "off"]
    far_on = [p for p in on if p.model_v_lin - vos >= SLOPE_FIT_FROM_V]
    cut = off_from_v(neuron)
    far_off = [p for p in off if vos - p.model_v_lin >= cut]
    fit = _line(far_on)
    if fit is None:
        warnings.append(f"{len(far_on)} points {SLOPE_FIT_FROM_V} V above the kink: no slope")
    if len(far_off) < MIN_FIT_POINTS:
        warnings.append(f"{len(far_off)} points {cut} V below the kink (DR-20, DR-35)")
    model_slope = model.slope(neuron, swept)
    x_mean = float(x[:, k].mean())
    v_mean = float(model.v_lin(neuron, x.mean(axis=0), np.array([ref.mean()]), vos)[0])
    model_kink = x_mean + (vos - v_mean) / model_slope
    line = _line(on)
    near_off = float(np.mean([p.h for p in off])) if off else None
    kink = None if line is None or near_off is None else (near_off - line[1]) / line[0]
    outs = [p.out for p in far_off if p.out is not None]
    up = {p.code: p.h for p in usable if p.direction == "up"}
    diffs = [abs(p.h - up[p.code]) * 1e3 for p in usable if p.direction == "down" and p.code in up]
    if plan.probe_map.get(out_node) is None:
        warnings.append("op-amp output not read: out_off can't be judged")
    if len(found) < len(plan.sequence):
        warnings.append(f"{len(found)} of {len(plan.sequence)} points measured")
    own = {p.id for p in model.positions if p.opamp == f"L1.{neuron}"}
    return C4Result(
        run_id=run_id,
        neuron=neuron,
        swept=swept,
        rest=plan.rest,
        calibration=cal_name,
        vos_mv=vos * 1e3,
        inverters={n: inv.source for n, inv in model.inverters.items()},
        unmeasured=tuple(u for u in model.unmeasured if u in own),
        points=pts,
        slope=None if fit is None else fit[0],
        model_slope=model_slope,
        slope_points=len(far_on),
        off_level_mv=float(np.mean([p.h for p in far_off])) * 1e3 if far_off else None,
        off_points=len(far_off),
        off_from_v=cut,
        kink_mv=None if kink is None else kink * 1e3,
        model_kink_mv=model_kink * 1e3,
        out_off_v=float(np.mean(outs)) if outs else None,
        knee=knee(usable, vos),
        rms_mv=_rms([p.residual_mv for p in usable]),
        up_down_max_mv=max(diffs) if diffs else None,
        others=_others(found, model, neuron),
        hold_sd_mv=hold_sd,
        warnings=warnings,
    )
