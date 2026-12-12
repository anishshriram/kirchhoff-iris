"""The S4 circuits as netlists (Q14 S4, roadmap 1.5): the BENCH neuron and an L1 slice.

BENCH: the neuron on board D as built (roadmap 5.1): measured Rf and weights from
`bench.json` (as ratios to R_gold, scaled by its nominal 10k: only the ratios set DC),
x1-x3 straight into (-), Vos trimmed so the simulated op-amp's offset equals the C1
value, and ref from the divider follower (half A, C1 Vos 0.00 mV).

L1 slice: chosen hidden neurons with ideal (M1) parts from `weights.json`, their
inverted rows driven by real inverters, every other resistor on those rows and on h
ending at an op-amp (-) input that is not simulated (an ideal virtual ground at ref,
Vos = 0, as in M1). The S2 model then gives every node exactly (DR-12: h_off = 0).
"""

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from kiris import network, spice
from kiris import positions as pos
from kiris.convert import FloatArray
from kiris.experiments.bench import INPUTS
from kiris.experiments.bench_model import BenchModel

GOLD_OHMS = 10_000.0  # the jig's R_gold, nominal (Q7): ratios become ohms
BENCH_STAGE = "BENCH.h1"
BENCH_H = "h1"
BENCH_REF_VOS = 0.0  # C1 half A (ref follower), C0 applied: 0.00 mV
SUPPLY_V = 5.0  # nominal (M1); BENCH 5V was 4.98 V on board E, which moves ref, not x
SWEEP_NODE = "sw"


def trimmed_vos(target: float, intrinsic: float) -> float:
    """The `level2` Vos that makes the simulated offset equal `target` (V).

    `intrinsic` is the offset the model shows as a C1-style follower with Vos = 0
    (finite gain): the parameter adds to it, so nothing is fitted (Q11).
    """
    return target - intrinsic


def follower_netlist(title: str, vos: float) -> spice.Netlist:
    """C1 setup: one half as a follower of ref through Rf, read as out - ref (.op)."""
    net = spice.Netlist(title)
    spice.supply(net, SUPPLY_V, BENCH_REF_VOS)
    net.op_amp("dut", spice.REF_NODE, "dut_n", "dut_o", vos)
    net.resistor("dut_rf", "dut_o", "dut_n", pos.RF_OHMS)
    net.directives.append(".op")
    return net


def pwl(times: Sequence[float], values: Sequence[float]) -> str:
    """An LTspice PWL source value from matching time (s) and value (V) lists."""
    if len(times) != len(values) or not times:
        raise ValueError("PWL needs matching, non-empty time and value lists")
    if any(b <= a for a, b in itertools.pairwise(times)):
        raise ValueError("PWL times must increase")
    return "PWL(" + " ".join(f"{t:.9g} {v:.9g}" for t, v in zip(times, values, strict=True)) + ")"


def step_table(values: Iterable[float], param: str = "n") -> str:
    """table(param, 1, v1, 2, v2, ...): the value for `.step param n 1 N 1`."""
    pairs = ",".join(f"{i},{v:.9g}" for i, v in enumerate(values, start=1))
    return f"table({param},{pairs})"


@dataclass(frozen=True)
class BenchCase:
    """The BENCH neuron netlist without analysis directives, and what it was built from."""

    net: spice.Netlist
    vos_param: float


def bench_netlist(
    model: BenchModel, inputs: Sequence[str], vos_param: float, title: str = "BENCH neuron"
) -> BenchCase:
    """BENCH neuron with x1-x3 at the given expressions (volts from ref, e.g. "V(sw)")."""
    if len(inputs) != len(INPUTS):
        raise ValueError(f"BENCH has {len(INPUTS)} inputs")
    net = spice.Netlist(title)
    spice.supply(net, SUPPLY_V, BENCH_REF_VOS)
    for row, expr in zip(INPUTS, inputs, strict=True):
        spice.input_row(net, row, expr)
    weights = [
        (w.position, row, w.ratio * GOLD_OHMS) for row, w in zip(INPUTS, model.weights, strict=True)
    ]
    rf = model.rf.ratio * GOLD_OHMS
    spice.hidden_neuron(net, BENCH_STAGE, BENCH_H, rf, weights, vos_param)
    return BenchCase(net, vos_param)


def _line_node(line: str) -> str:
    """The netlist node at the far end of a resistor whose source line is `line`."""
    if line == pos.GND:
        return spice.GROUND
    if line == pos.FIVE_V:
        return spice.SUPPLY_NODE
    return spice.node(line)


def l1_netlist(
    positions: tuple[pos.Position, ...],
    hidden: Sequence[str],
    inverters: Sequence[str],
    inputs: Sequence[str],
    title: str,
) -> spice.Netlist:
    """An L1 slice with ideal parts: `hidden` neurons and `inverters` (e.g. "x2bar").

    `inputs` are the x1-x4 expressions (volts from ref). Inverted rows a hidden neuron
    uses must be among `inverters`. Every other resistor on a simulated row or h is a
    load to a virtual ground at ref.
    """
    if len(inputs) != network.N_INPUTS:
        raise ValueError(f"L1 has {network.N_INPUTS} inputs")
    stages = {f"L1.{h}" for h in hidden} | {f"L1.{i}" for i in inverters}
    net = spice.Netlist(title)
    spice.supply(net, SUPPLY_V)
    for row, expr in zip(network.INPUT_NAMES, inputs, strict=True):
        spice.input_row(net, row, expr)
    for inv in inverters:
        ra, rb = (next(p for p in positions if p.id == f"L1.{inv}.{r}") for r in ("ra", "rb"))
        spice.inverter(net, f"L1.{inv}", ra.source, ra.ideal_ohms, rb.ideal_ohms, 0.0)
    for h in hidden:
        mine = [p for p in positions if p.opamp == f"L1.{h}"]
        rf = next(p for p in mine if p.role == pos.Role.FEEDBACK)
        ins = [(p.id, _line_node(p.source), p.ideal_ohms) for p in mine if p is not rf]
        missing = {p.source for p in mine if p.source.endswith("bar")} - set(inverters)
        if missing:
            raise ValueError(f"{h} needs the inverters {sorted(missing)}")
        spice.hidden_neuron(net, f"L1.{h}", h, rf.ideal_ohms, ins, 0.0)
    simulated_lines = set(inverters) | set(hidden)
    for p in positions:
        if p.source in simulated_lines and p.opamp not in stages:
            spice.virtual_ground_load(net, p.id, spice.node(p.source), p.ideal_ohms)
    return net


def worst_flowers(h: FloatArray, column: int) -> tuple[int, int]:
    """Indices of the flowers with the lowest and highest h in `column`."""
    return int(np.argmin(h[:, column])), int(np.argmax(h[:, column]))
