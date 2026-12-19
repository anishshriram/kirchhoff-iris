"""The BENCH neuron's model from measured parts and offsets (roadmap 5.2, Q14 M3-M4).

`data/build/bench.json` names, for each BENCH position ID, the jig run in `data/raw/`
that measured it, and the C1 run that measured Vos. Nothing is typed in by hand
(Q15): each part is the mean of its run's take means of R / R_gold (Q7), and Vos is
h - ref in the C1 run with C0 applied (Q11). The model needs only resistor ratios
(Rf / R_k and the noise gain), so R_gold cancels and the ratios stand in for ohms.

Prediction, Q6 and DR-12: V_lin = -Rf * sum(x_k / R_k) + Vos * NG and h = max(V_lin,
h_off), with h_off = Vos because only Rf is on h. Inputs are the measured readbacks
relative to ref (Q8).

C0 (DR-20, DR-26): bench.json keeps a dated list of pinned C0 files; each run uses the
file pinned when it was taken, so a later re-pin leaves earlier results unchanged.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kiris import calibration, circuit, paths, runs
from kiris.convert import Calibration, FloatArray, jig_ratio, node_minus_ref
from kiris.experiments.bench import INPUTS, Plan
from kiris.rawdata import load_jig_run, load_meas_run

BENCH_FILE = paths.DATA_DIR / "build" / "bench.json"
RF_ID = "BENCH.h1.rf"
WEIGHT_IDS = tuple(f"BENCH.h1.{k}" for k in INPUTS)  # Q12 naming, on the BENCH board
PART_EXPERIMENT = "Parts"
VOS_EXPERIMENT = "C1"


class BenchModelError(ValueError):
    """bench.json or a run it names can't give a part value or Vos."""


@dataclass(frozen=True)
class Part:
    """One measured resistor: R / R_gold from its jig run, with that run's spread."""

    position: str
    run_id: str
    ratio: float
    take_to_take_percent: float


@dataclass(frozen=True)
class BenchModel:
    """Measured Rf, weights (as ratios to R_gold) and Vos (V) of the BENCH neuron."""

    rf: Part
    weights: tuple[Part, Part, Part]  # x1, x2, x3
    vos: float
    vos_run: str

    @property
    def h_off(self) -> float:
        """DR-12: only Rf is on h, its far end at the (-) input (ref + Vos)."""
        return circuit.off_level([(self.rf.ratio, self.vos)])

    def v_lin(self, x: FloatArray) -> FloatArray:
        """V_lin for inputs x (N, 3), volts from ref."""
        x = np.atleast_2d(x)
        inputs = [(w.ratio, x[:, k]) for k, w in enumerate(self.weights)]
        return circuit.linear_stage(self.rf.ratio, inputs, self.vos)

    def h(self, x: FloatArray) -> FloatArray:
        """h relative to ref for inputs x (N, 3)."""
        return circuit.rectify(self.v_lin(x), self.h_off)

    def slope(self, swept: int) -> float:
        """dh / dx_swept with the neuron on: -Rf / R_swept."""
        return -self.rf.ratio / self.weights[swept].ratio

    def kink(self, swept: int, others: FloatArray) -> float:
        """The swept input (V from ref) where V_lin = h_off, the rest at `others` (3,)."""
        x = np.array(others, dtype=np.float64)
        x[swept] = 0.0
        return float((self.h_off - self.v_lin(x)[0]) / self.slope(swept))


def part_from_run(position: str, folder: Path) -> Part:
    """R / R_gold from a jig run: the mean of its take means (each take weighted equally)."""
    run = load_jig_run(folder)
    if run.meta["experiment"] != PART_EXPERIMENT:
        raise BenchModelError(f"{folder.name} is not a {PART_EXPERIMENT} run")
    if runs.stopped_early(run.meta):
        raise BenchModelError(f"{folder.name} stopped early")
    if not str(run.meta["notes"]).startswith(position):
        raise BenchModelError(f"{folder.name}: notes do not start with {position}")
    means = np.array([float(np.mean(jig_ratio(take))) for take in run.takes])
    spread = float(np.std(means, ddof=1) / np.mean(means) * 100) if len(means) > 1 else 0.0
    return Part(position, folder.name, float(np.mean(means)), spread)


def vos_from_run(folder: Path, node: str, calibration: Calibration) -> float:
    """Vos (V) of the op-amp whose follower output is `node`: mean(node - ref), C0 applied.

    `node` is a column of the run's layout (se3 or diff4, DR-29); `calibration` must
    be of the same layout.
    """
    run = load_meas_run(folder, frozenset({"se3", "diff4"}))
    if run.meta["experiment"] != VOS_EXPERIMENT:
        raise BenchModelError(f"{folder.name} is not a {VOS_EXPERIMENT} run")
    if calibration.adc != run.layout.name:
        raise BenchModelError(
            f"{folder.name} is {run.layout.name}; its C0 file is {calibration.adc} (DR-29)"
        )
    # DR-30: the hold take checks stability; Vos comes from the takes after it.
    rel = node_minus_ref(np.concatenate(run.measured_takes), run.layout, calibration)
    if node not in rel:
        raise BenchModelError(f"{folder.name}: no {node} column in the {run.layout.name} layout")
    return float(np.mean(rel[node]))


MINUS_SOURCE = "minus"  # DR-32: Vos read at the (-) input during each sweep
MINUS_ON_FROM_V = 0.2  # DR-32, DR-18: on-side takes with h - ref at least this high


def minus_vos(h: FloatArray, minus: FloatArray) -> float:
    """DR-32: Vos (V) as the mean (-) node minus ref over the on-side takes.

    `h` and `minus` are per-take means (V from ref). Only takes with h at least
    MINUS_ON_FROM_V above ref count: there D2 conducts and the loop holds the virtual
    ground, away from the knee (DR-18 points).
    """
    on = np.asarray(h) >= MINUS_ON_FROM_V
    if not on.any():
        raise BenchModelError(f"no take with h at least {MINUS_ON_FROM_V} V above ref (DR-32)")
    return float(np.mean(np.asarray(minus)[on]))


def vos_from_sweep(folder: Path, node: str, calibration: Calibration) -> float:
    """Vos (V) from a BENCH sweep whose `node` column reads the (-) input (DR-32)."""
    run = load_meas_run(folder, frozenset({"se3", "diff4"}))
    if run.meta["experiment"] != "BENCH":
        raise BenchModelError(f"{folder.name} is not a BENCH sweep (DR-32)")
    if calibration.adc != run.layout.name:
        raise BenchModelError(
            f"{folder.name} is {run.layout.name}; its C0 file is {calibration.adc} (DR-29)"
        )
    plan = Plan.from_json((folder / "plan.json").read_text())
    h_col = plan.nodes["h"]
    h_means, minus_means = [], []
    for point in range(len(plan.sequence)):
        take = plan.fitted_take(point)
        if take > len(run.takes):
            break
        rel = node_minus_ref(run.takes[take - 1], run.layout, calibration)
        if node not in rel:
            raise BenchModelError(f"{folder.name}: no {node} column in {run.layout.name}")
        h_means.append(float(np.mean(rel[h_col])))
        minus_means.append(float(np.mean(rel[node])))
    return minus_vos(np.array(h_means), np.array(minus_means))


def vos_run_for(run_id: str | None = None, path: Path = BENCH_FILE) -> tuple[str, str, str]:
    """(run, node, source) that gives the model's Vos for `run_id` (newest when None).

    A follower entry names its C1 run. A DR-32 entry ("source": "minus") is in force
    from its run's time, and each BENCH sweep from then on gives its own Vos.
    """
    entry = vos_for_run(run_id, path)
    source = entry.get("source", "follower")
    run = entry["run"]
    if source == MINUS_SOURCE and run_id is not None and run_id.startswith("BENCH_"):
        run = run_id
    return run, entry.get("node", "h1"), source


def _vos_listed(doc: Mapping[str, object]) -> list[dict[str, str]]:
    raw_entries = doc.get("vos") or []
    listed = raw_entries if isinstance(raw_entries, list) else [raw_entries]
    return [
        {str(k): str(v) for k, v in e.items()}
        for e in listed
        if isinstance(e, dict) and e.get("run")
    ]


def vos_entries(path: Path = BENCH_FILE) -> list[dict[str, str]]:
    """bench.json's Vos runs, oldest first: one `{run, node, about}` or a dated list.

    Like the C0 pins (DR-26), each Vos run is in force from its own run time until the
    next one's, so a newer C1 never re-judges sweeps taken before it (owner, 2026-12-17).
    """
    doc = json.loads(path.read_text()) if path.is_file() else {}
    entries = _vos_listed(doc)
    if not entries:
        raise BenchModelError(f"{path} names no Vos run")
    return sorted(entries, key=lambda e: run_time(e["run"]))


def vos_for_run(run_id: str | None = None, path: Path = BENCH_FILE) -> dict[str, str]:
    """The Vos entry in force when `run_id` was taken; the newest when None.

    A run older than every Vos run uses the first, as before the history existed.
    """
    history = vos_entries(path)
    if run_id is None:
        return history[-1]
    t = run_time(run_id)
    in_force = [e for e in history if run_time(e["run"]) <= t]
    return in_force[-1] if in_force else history[0]


def load(
    calibration: Calibration,
    path: Path = BENCH_FILE,
    raw: Path = paths.RAW_DIR,
    run_id: str | None = None,
) -> BenchModel:
    """The model from bench.json and the runs it names in `raw`, for a run taken as `run_id`.

    `calibration` must be the C0 file `model_calibration` gives for the same `run_id`.
    """
    if not path.is_file():
        raise BenchModelError(f"{path} is missing")
    doc = json.loads(path.read_text())
    parts = doc.get("parts", {})
    missing = sorted({RF_ID, *WEIGHT_IDS} - set(parts))
    if missing:
        raise BenchModelError(f"bench.json has no run for {missing}")

    def part(pid: str) -> Part:
        folder = raw / str(parts[pid])
        if not folder.is_dir():
            raise BenchModelError(f"{pid}: run {folder.name} is not in {raw}")
        return part_from_run(pid, folder)

    vos_name, node, source = vos_run_for(run_id, path)
    vos_folder = raw / vos_name
    if not vos_folder.is_dir():
        raise BenchModelError(f"bench.json vos run {vos_name} is not in {raw}")
    w1, w2, w3 = (part(pid) for pid in WEIGHT_IDS)
    if source == MINUS_SOURCE:
        vos = vos_from_sweep(vos_folder, node, calibration)
    else:
        vos = vos_from_run(vos_folder, node, calibration)
    return BenchModel(rf=part(RF_ID), weights=(w1, w2, w3), vos=vos, vos_run=vos_folder.name)


_RUN_TIME = re.compile(r"(?P<t>\d{4}-\d\d-\d\dT\d\d-\d\d)(?:-(?P<n>\d+))?$")


def run_time(run_id: str) -> tuple[str, int]:
    """Sortable time of a run ID (`E0_2026-12-11T13-33-2` -> ("2026-12-11T13-33", 2))."""
    match = _RUN_TIME.search(run_id)
    if match is None:
        raise BenchModelError(f"{run_id}: no run time in the ID")
    return match["t"], int(match["n"] or 1)


def pins(path: Path = BENCH_FILE, directory: Path = calibration.C0_DIR) -> list[Path]:
    """Every C0 file bench.json has pinned, oldest first (DR-20, DR-26).

    A pin is in force from its own C0 run's time until the next pin's.
    """
    doc = json.loads(path.read_text()) if path.is_file() else {}
    entries = doc.get("calibration", {}).get("pins") or []
    if not entries:
        raise BenchModelError(f"{path} pins no calibration file")
    found = []
    for entry in entries:
        file = directory / str(entry.get("file", ""))
        if not entry.get("file") or not file.is_file():
            raise BenchModelError(f"pinned calibration {file} is missing")
        found.append(file)
    return sorted(found, key=lambda f: run_time(f.stem))


def pinned_calibration(path: Path = BENCH_FILE, directory: Path = calibration.C0_DIR) -> Path:
    """The C0 file pinned now (the newest pin): the default for new comparisons."""
    return pins(path, directory)[-1]


def pin_for_run(
    run_id: str,
    path: Path = BENCH_FILE,
    directory: Path = calibration.C0_DIR,
    *,
    before: bool = False,
) -> Path | None:
    """DR-26: the C0 file pinned when `run_id` was taken (the newest pin not after it).

    A run older than every pin uses the first pin, as before the history existed
    (DR-20). With `before`, a C0 run gets the pin in force before it, or None.
    """
    t = run_time(run_id)
    history = pins(path, directory)
    in_force = [f for f in history if (run_time(f.stem) < t if before else run_time(f.stem) <= t)]
    if in_force:
        return in_force[-1]
    return None if before else history[0]


def model_calibration(
    path: Path = BENCH_FILE, directory: Path = calibration.C0_DIR, run_id: str | None = None
) -> Path:
    """The C0 file for the model's Vos: pinned when its run was taken (DR-26).

    The Vos run is the one in force for `run_id` (the newest when None); under DR-32
    it is the sweep itself, so the sweep and its Vos share one C0 file.
    """
    vos_run = vos_run_for(run_id, path)[0]
    found = pin_for_run(vos_run, path, directory)
    assert found is not None  # before=False always returns a pin
    return found


def role_of(run_id: str, path: Path = BENCH_FILE) -> str:
    """What bench.json does with a run: names it for a part or Vos, supersedes it, or neither."""
    doc = json.loads(path.read_text()) if path.is_file() else {}
    for pid, name in doc.get("parts", {}).items():
        if name == run_id:
            return f"{pid} in the BENCH model"
    if any(e["run"] == run_id for e in _vos_listed(doc)):
        return "Vos in the BENCH model"
    if run_id in doc.get("superseded", {}):
        return f"superseded: {doc['superseded'][run_id]}"
    return "not used by the BENCH model"
