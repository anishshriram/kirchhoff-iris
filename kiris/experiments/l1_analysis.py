"""L1 sweep takes and the C2 inverter fits (roadmap 6.5, DR-34).

Every fitted take is averaged after C0 (Q11) and read against ref (diff4, DR-29).
C2 fits each read x-bar line against its own input's readback over that input's
sweep: x-bar = gain * x + offset. Roadmap 6.5's check: gain -1 within GAIN_LIMIT_PCT
and offset within about OFFSET_LIMIT_MV (2 x Vos plus mismatch). The fits are what
the C4 model uses for the x-bar lines (DR-34): the newest C2 run before the sweep
that read each line, from the same folder of runs.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kiris import positions as pos
from kiris import runs
from kiris.convert import Calibration, FloatArray, node_minus_ref
from kiris.experiments.l1_model import Inverter
from kiris.experiments.l1_plan import Plan
from kiris.network import HIDDEN_NAMES, INPUT_NAMES
from kiris.rawdata import IncompleteRunError, MeasRun, RawDataError, load_meas_run, read_metadata

CLIP_CODE = 32767  # GAIN_ONE full scale (Q10)
GAIN_LIMIT_PCT = 0.1  # roadmap 6.5
OFFSET_LIMIT_MV = 10.0  # roadmap 6.5 "about +-10 mV"


@dataclass(frozen=True)
class Take:
    """One fitted take's means: inputs and nodes relative to ref, ref absolute (V)."""

    swept: str
    code: int
    direction: str  # "up" or "down"
    x: tuple[float, float, float, float]
    ref: float
    h: tuple[float, float, float, float]
    probes: dict[str, float]  # by node name ("x1bar", "h2.minus", "h2.out")
    h_sd_mv: tuple[float, float, float, float]
    clipped: frozenset[str] = field(default=frozenset())  # nodes at full scale


def load(folder: Path) -> tuple[MeasRun, Plan]:
    """An L1 sweep folder: meas.csv and plan.json (diff4 only)."""
    meta = read_metadata(folder)
    if runs.stopped_early(meta) and not (folder / "meas.csv").is_file():
        raise IncompleteRunError(f"{folder.name}: stopped before any take")
    run = load_meas_run(folder, frozenset({"diff4"}))
    plan = Plan.from_json((folder / "plan.json").read_text())
    if plan.experiment != meta["experiment"]:
        raise RawDataError(f"{folder.name}: plan.json is {plan.experiment}")
    return run, plan


def _four(
    rel: dict[str, FloatArray], names: tuple[str, ...], how: str
) -> tuple[float, float, float, float]:
    """Mean (V) or per-round spread (mV) of four nodes."""
    v = [float(rel[n].mean() if how == "mean" else rel[n].std(ddof=1) * 1e3) for n in names]
    return v[0], v[1], v[2], v[3]


def takes(run: MeasRun, plan: Plan, cal: Calibration) -> list[Take]:
    """Every fitted take the run holds, in sequence order."""
    index = run.layout.index
    per_input = 2 * len(plan.codes)
    found: list[Take] = []
    for i, (swept, code) in enumerate(plan.sequence):
        number = plan.fitted_take(i)
        if number > len(run.takes):
            break
        codes = run.takes[number - 1]
        rel = node_minus_ref(codes, run.layout, cal)
        columns = {**{n: n for n in (*INPUT_NAMES, *HIDDEN_NAMES)}, **plan.probe_map}
        clipped = frozenset(
            n for n, c in columns.items() if (codes[:, index(c)] >= CLIP_CODE).any()
        )

        found.append(
            Take(
                swept=swept,
                code=code,
                direction="up" if i % per_input < len(plan.codes) else "down",
                x=_four(rel, INPUT_NAMES, "mean"),
                ref=float(rel["ref"].mean()),
                h=_four(rel, HIDDEN_NAMES, "mean"),
                probes={node: float(rel[c].mean()) for node, c in plan.probe_map.items()},
                h_sd_mv=_four(rel, HIDDEN_NAMES, "sd"),
                clipped=clipped,
            )
        )
    return found


@dataclass(frozen=True)
class InverterFit:
    """One x-bar line against its input over that input's sweep."""

    name: str
    gain: float
    offset_mv: float
    parts_gain: float | None  # -Rb / Ra from placement.csv, when both are measured
    rms_mv: float
    up_down_max_mv: float | None
    points: int

    @property
    def gain_error_pct(self) -> float:
        """Gain against -1, in %."""
        return (-self.gain - 1.0) * 100

    @property
    def gain_ok(self) -> bool:
        """Roadmap 6.5: gain -1 within GAIN_LIMIT_PCT."""
        return abs(self.gain_error_pct) <= GAIN_LIMIT_PCT

    @property
    def offset_ok(self) -> bool:
        """Roadmap 6.5: offset within about OFFSET_LIMIT_MV."""
        return abs(self.offset_mv) <= OFFSET_LIMIT_MV


@dataclass(frozen=True)
class C2Result:
    """Everything the C2 report quotes."""

    run_id: str
    calibration: str
    fits: list[InverterFit]
    warnings: list[str]


def fit_inverter(found: list[Take], name: str, parts_gain: float | None) -> InverterFit | None:
    """x-bar against x over the takes sweeping its input; None if fewer than 3 usable."""
    k = name.removesuffix("bar")
    use = [t for t in found if t.swept == k and name in t.probes and not t.clipped]
    if len(use) < 3:
        return None
    xs = np.array([t.x[INPUT_NAMES.index(k)] for t in use])
    ys = np.array([t.probes[name] for t in use])
    gain, offset = np.polyfit(xs, ys, 1)
    residual = ys - (gain * xs + offset)
    up = {t.code: t.probes[name] for t in use if t.direction == "up"}
    diffs = [
        abs(t.probes[name] - up[t.code]) * 1e3
        for t in use
        if t.direction == "down" and t.code in up
    ]
    return InverterFit(
        name,
        float(gain),
        float(offset * 1e3),
        parts_gain,
        float(np.sqrt(np.mean(residual**2)) * 1e3),
        max(diffs) if diffs else None,
        len(use),
    )


def analyse_c2(
    run: MeasRun, plan: Plan, cal: Calibration, cal_name: str, parts: dict[str, float]
) -> C2Result:
    """Roadmap 6.5 for each x-bar line the run read. `parts` holds measured ohms by ID."""
    found = takes(run, plan, cal)
    fits: list[InverterFit] = []
    warnings: list[str] = []
    for name in (n for n in pos.L1_INVERTERS if n in plan.probe_map):
        ra, rb = parts.get(f"L1.{name}.ra"), parts.get(f"L1.{name}.rb")
        fit = fit_inverter(found, name, None if ra is None or rb is None else -rb / ra)
        if fit is None:
            warnings.append(f"{name}: fewer than 3 unclipped points, no fit")
        else:
            fits.append(fit)
    if len(found) < len(plan.sequence):
        warnings.append(f"{len(found)} of {len(plan.sequence)} points measured")
    return C2Result(run.folder.name, cal_name, fits, warnings)


def c2_runs_before(folder: Path) -> list[Path]:
    """Complete C2 runs in `folder`'s parent taken no later than it, oldest first.

    Ordered by metadata date: run-ID suffixes count per experiment, so IDs from the
    same minute don't say which came first.
    """
    when = str(read_metadata(folder)["date"])
    found: list[tuple[str, Path]] = []
    for meta_file in folder.parent.glob("C2_*/metadata.json"):
        meta = read_metadata(meta_file.parent)
        if str(meta["date"]) <= when and not runs.stopped_early(meta):
            found.append((str(meta["date"]), meta_file.parent))
    return [f for _, f in sorted(found)]


def fits_for(results: list[C2Result]) -> dict[str, Inverter]:
    """The newest fit of each x-bar line over C2 results given oldest first (DR-34)."""
    fits: dict[str, Inverter] = {}
    for result in results:
        for fit in result.fits:
            fits[fit.name] = Inverter(fit.gain, fit.offset_mv / 1e3, result.run_id)
    return fits
