"""Monte Carlo of the built circuit before calibration (Q14 S3, roadmap 1.4).

Each trial draws one possible circuit and runs the circuit model on it (Q6 equations,
DR-12 h_off), then reads it the way the instrument does. The sources, each switchable:

- rounding: the picked parts' nominal values (M2) instead of the trained ones (M1).
- tolerance: every physical resistor of every unit (the `parts` column of placement.csv:
  single, series, parallel and the DR-23 three-part forms) off by its own draw.
- vos: U(+-4.5 mV) on the 15 halves and on the ref buffer (MCP6002 maximum).
- divider: the two 10k parts of the ref divider off by their own draws (Q6: ref moves,
  so the bias lines move).
- supply: 5V from U(4.95, 5.02 V); it moves ref, the 5V bias line and the DAC outputs.
- dac: each input set to a 12-bit code computed for a nominal 5 V (Q8).
- adc: every node and ref read with a 125 uV step (Q10, GAIN_ONE), node minus ref.

Tolerances come from `Spec`: normal with sd 0.85% (the measured spread of the 10k pack,
roadmap 4.3) as the main case, and uniform +-1% as a sensitivity check.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from kiris import circuit, network, picker
from kiris import positions as pos
from kiris.convert import FloatArray

SOURCES = ("rounding", "tolerance", "vos", "divider", "supply", "dac", "adc")
NORMAL, UNIFORM = "normal", "uniform"
V5_NOMINAL = circuit.V_5V_NOMINAL
DIVIDER_OHMS = 10e3  # Q6
DAC_CODES = 4096  # MCP4725, 12 bits, full scale = its supply (Q8)
ADC_LSB = 125e-6  # Q10: GAIN_ONE

_VALUE = re.compile(r"^(\d+(?:\.\d+)?)([kM]?)$")


@dataclass(frozen=True)
class Spec:
    """The size of each source."""

    tolerance: str = NORMAL
    tol: float = 0.0085  # sd (normal) or half-width (uniform), as a fraction
    vos_limit: float = 4.5e-3  # V, MCP6002 datasheet maximum
    supply: tuple[float, float] = (4.95, 5.02)  # V, USB 5V under the Uno's load
    adc_lsb: float = ADC_LSB


def ohms_of(text: str) -> float:
    """A kit-style value (`330`, `2.2k`, `1M`) in ohms; inverse of `picker.name`."""
    match = _VALUE.match(text.strip())
    if not match:
        raise ValueError(f"{text!r} is not a resistor value")
    return float(match[1]) * {"": 1.0, "k": 1e3, "M": 1e6}[match[2]]


def parse_part(label: str) -> picker.Part:
    """The unit a `parts` label names (the inverse of `picker.Part.label`, DR-23)."""
    mixed = re.fullmatch(r"\(([^()]+)\)(\+|\|\|)([^()]+)", label)
    if mixed:
        inner, outer, last = mixed.groups()
        sep = "||" if outer == "+" else "+"
        a, b = inner.split(sep)
        kind = picker.PAR_THEN_SERIES if outer == "+" else picker.SERIES_THEN_PAR
        return picker.Part((ohms_of(a), ohms_of(b), ohms_of(last)), kind)
    if "||" in label:
        return picker.Part(tuple(ohms_of(v) for v in label.split("||")), picker.PARALLEL)
    values = tuple(ohms_of(v) for v in label.split("+"))
    return picker.Part(values, picker.SINGLE if len(values) == 1 else picker.SERIES)


@dataclass(frozen=True)
class Build:
    """What a trial varies: each position's unit, and its M1 and M2 values."""

    positions: tuple[pos.Position, ...]
    parts: Mapping[str, picker.Part]
    nominal: Mapping[str, float]

    @property
    def ideal(self) -> dict[str, float]:
        """The trained values (M1)."""
        return {p.id: p.ideal_ohms for p in self.positions}


@dataclass(frozen=True)
class Trial:
    """One drawn circuit: its parameters and its supply."""

    params: circuit.CircuitParams
    v5: float
    divider: tuple[float, float]  # top, bottom (ohms)
    ref_vos: float


def deviation(spec: Spec, rng: np.random.Generator, size: int) -> FloatArray:
    """Fractional part errors from the spec's distribution."""
    if spec.tolerance == NORMAL:
        return rng.normal(0.0, spec.tol, size)
    if spec.tolerance == UNIFORM:
        return rng.uniform(-spec.tol, spec.tol, size)
    raise ValueError(f"unknown tolerance {spec.tolerance!r}")


def draw(build: Build, spec: Spec, sources: Iterable[str], rng: np.random.Generator) -> Trial:
    """One circuit with the given sources on. Every draw is made whatever is on, so a
    trial's random state does not depend on which sources are switched on."""
    on = set(sources)
    unknown = on - set(SOURCES)
    if unknown:
        raise ValueError(f"unknown sources {sorted(unknown)}")
    base = dict(build.nominal) if "rounding" in on else build.ideal
    ohms: dict[str, float] = {}
    for p in build.positions:
        part = build.parts[p.id]
        errors = deviation(spec, rng, len(part.values))
        factor = 1.0
        if "tolerance" in on:
            values = tuple(v * (1 + e) for v, e in zip(part.values, errors, strict=True))
            factor = replace(part, values=values).ohms / part.ohms
        ohms[p.id] = base[p.id] * factor
    offsets = rng.uniform(-spec.vos_limit, spec.vos_limit, len(pos.OPAMPS) + 1)
    if "vos" not in on:
        offsets[:] = 0.0
    divider = DIVIDER_OHMS * (1 + deviation(spec, rng, 2))
    if "divider" not in on:
        divider[:] = DIVIDER_OHMS
    v5 = float(rng.uniform(*spec.supply))
    if "supply" not in on:
        v5 = V5_NOMINAL
    v_ref = v5 * divider[1] / divider.sum() + offsets[-1]
    vos = dict(zip(pos.OPAMPS, (float(v) for v in offsets[:-1]), strict=True))
    params = circuit.CircuitParams(ohms, vos, float(v_ref), v5)
    return Trial(params, v5, (float(divider[0]), float(divider[1])), float(offsets[-1]))


def dac_inputs(x: FloatArray, trial: Trial, quantize: bool) -> FloatArray:
    """The rows' voltage from ref for target inputs x (Q3, Q8).

    The code is computed for a nominal 5 V and ref at 2.5 V; the DAC's full scale is
    its own supply, so the row lands at code/4096 * 5V, measured from the drawn ref.
    """
    fraction = (x + circuit.V_REF_NOMINAL) / V5_NOMINAL
    if quantize:
        fraction = np.clip(np.round(fraction * DAC_CODES), 0, DAC_CODES - 1) / DAC_CODES
    result: FloatArray = fraction * trial.v5 - trial.params.v_ref
    return result


def read(v: FloatArray, v_ref: float, lsb: float | None) -> FloatArray:
    """What the instrument reports for a node at v from ref: node minus ref, each read
    absolute with an `lsb` step (Q10); exact when lsb is None."""
    if lsb is None:
        return v
    result: FloatArray = np.round((v_ref + v) / lsb) * lsb - np.round(v_ref / lsb) * lsb
    return result


MEASURED = ("x", "h", "y")


def measured(nodes: network.Nodes) -> FloatArray:
    """The 11 measured nodes (Q10: x1-x4, h1-h4, y1-y3), flowers by node."""
    return np.column_stack([nodes.x, nodes.h, nodes.y])


def run_trials(
    build: Build,
    spec: Spec,
    sources: Sequence[str],
    x: FloatArray,
    n: int,
    seed: int,
) -> tuple[FloatArray, list[network.Nodes], list[Trial]]:
    """n trials over the flowers x: instrument readings (n, flowers, 11), truth, trials."""
    rng = np.random.default_rng(seed)
    lsb = spec.adc_lsb if "adc" in sources else None
    readings = np.empty((n, x.shape[0], 11))
    truth: list[network.Nodes] = []
    trials: list[Trial] = []
    for k in range(n):
        trial = draw(build, spec, sources, rng)
        nodes = circuit.simulate(
            build.positions, trial.params, dac_inputs(x, trial, "dac" in sources)
        )
        readings[k] = read(measured(nodes), trial.params.v_ref, lsb)
        truth.append(nodes)
        trials.append(trial)
    return readings, truth, trials


def model(build: Build, level: str, x: FloatArray) -> FloatArray:
    """M1 (trained values) or M2 (nominal parts), no offsets, nominal ref: the 11 nodes."""
    ohms = build.ideal if level == "M1" else dict(build.nominal)
    params = circuit.CircuitParams(ohms, dict.fromkeys(pos.OPAMPS, 0.0))
    return measured(circuit.simulate(build.positions, params, x))


@dataclass(frozen=True)
class Calibration:
    """How well each calibrated quantity is known (Q11)."""

    jig_sd: float = 0.000287  # fraction: E0 take-to-take under DR-21 (0.0287%)
    vos_sd: float = 1e-4  # V: one Vos measurement (C1, C2, C5)


def calibrated(
    build: Build,
    trial: Trial,
    x: FloatArray,
    cal: Calibration,
    lsb: float,
    rng: np.random.Generator,
) -> FloatArray:
    """The model's prediction after calibration (M4-M5): the 11 measured nodes.

    Resistors (and the divider pair) as measured in the jig, every Vos as measured, ref
    and the input rows as read by the ADC (Q8), and 5V inferred from the measured ref,
    divider and ref-buffer Vos. `x` are the rows' true voltages from ref.
    """
    true = trial.params
    ohms = {k: v * (1 + rng.normal(0.0, cal.jig_sd)) for k, v in true.ohms.items()}
    vos = {k: v + rng.normal(0.0, cal.vos_sd) for k, v in true.vos.items()}
    top, bot = (d * (1 + rng.normal(0.0, cal.jig_sd)) for d in trial.divider)
    ref_vos = trial.ref_vos + rng.normal(0.0, cal.vos_sd)
    v_ref = float(np.round(true.v_ref / lsb) * lsb)
    v5 = (v_ref - ref_vos) * (top + bot) / bot
    x_read = read(x, true.v_ref, lsb)
    params = circuit.CircuitParams(ohms, vos, v_ref, v5)
    return measured(circuit.simulate(build.positions, params, x_read))


def thevenin_off(build: Build, ohms: Mapping[str, float]) -> dict[str, float]:
    """The resistance h sees when its neuron is off (DR-12): all loads in parallel."""
    out: dict[str, float] = {}
    for name in sorted({p.source for p in build.positions if p.source.startswith("h")}):
        if name.endswith("bar"):
            continue
        out[name] = 1.0 / sum(1.0 / ohms[p.id] for p in build.positions if p.source == name)
    return out
