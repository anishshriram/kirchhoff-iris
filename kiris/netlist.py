"""The whole network as one LTspice netlist, from positions and part values (Q14 S5).

Every resistor of L1 and L2 (Q6 circuits, Q12 position IDs) with the values a case
gives: nominal (M2) or measured from `placement.csv`, the 15 op-amp halves with their
Vos, and ref from the 10k divider and its follower (Q5, Q6). Inputs are behavioural
sources at V(ref) + x (Q3, Q8). `model_params` gives the circuit model (S2 equations,
DR-12) exactly the same values, so S5 compares SPICE with the model like for like.
The ref buffer is the only op-amp the model doesn't have: it enters as v_ref.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kiris import circuit, network, spice
from kiris import positions as pos


@dataclass(frozen=True)
class Values:
    """Part values for one case: ohms by position ID, Vos by op-amp half, ref and 5V."""

    ohms: Mapping[str, float]
    vos: Mapping[str, float]
    ref_vos: float = 0.0
    div_top: float = spice.DIVIDER_OHMS
    div_bot: float = spice.DIVIDER_OHMS
    v5: float = circuit.V_5V_NOMINAL

    @property
    def v_ref(self) -> float:
        """Absolute ref: the divider's midpoint plus the follower's Vos (Q6)."""
        return self.v5 * self.div_bot / (self.div_top + self.div_bot) + self.ref_vos


def model_params(values: Values, parts: "Parts | None" = None) -> circuit.CircuitParams:
    """The circuit model's parameters for the same parts (S2 equations, DR-12).

    With `parts`, the model also gets the netlist's open-loop gain and diode reverse
    current (DR-28); without, it is the ideal-op-amp, ideal-diode model.
    """
    aol, leak = parts.model_terms() if parts else (math.inf, 0.0)
    return circuit.CircuitParams(
        ohms=dict(values.ohms),
        vos=dict(values.vos),
        v_ref=values.v_ref,
        v_5v=values.v5,
        aol=aol,
        diode_leak=leak,
    )


def line_node(line: str) -> str:
    """The netlist node at the far end of a resistor whose source line is `line` (Q6)."""
    if line == pos.GND:
        return spice.GROUND
    if line == pos.FIVE_V:
        return spice.SUPPLY_NODE
    return spice.node(line)


def _stage_parts(
    positions: Sequence[pos.Position], stage: str, values: Values
) -> tuple[float, list[tuple[str, str, float]]]:
    """Rf (or Rb) of `stage`, and (ID, node, ohms) for every other resistor on its (-)."""
    mine = [p for p in positions if p.opamp == stage]
    feedback = [p for p in mine if p.role == pos.Role.FEEDBACK]
    if len(feedback) != 1:
        raise ValueError(f"{stage}: expected one feedback resistor, found {len(feedback)}")
    others = [(p.id, line_node(p.source), values.ohms[p.id]) for p in mine if p is not feedback[0]]
    return values.ohms[feedback[0].id], others


IDEAL_DIODE = "dideal"
IDEAL_DIODE_IS = 1e-14  # A: 10 fA
IDEAL_DIODE_MODEL = f".model {IDEAL_DIODE} D(Is={IDEAL_DIODE_IS:g} N=1 Rs=0)"
IDEAL_AVOL = 1e9  # gain error ~nV; 1e12 left the .op ill-conditioned (ref moved 37 uV)


@dataclass(frozen=True)
class Parts:
    """How the active parts are modelled: the datasheet op-amp and 1N4148, or near-ideal.

    Near-ideal parts remove the two DR-28 effects (finite open-loop gain, diode leakage),
    so SPICE and the plain model must then agree to well under a microvolt.
    """

    ideal_opamp: bool = False
    ideal_diode: bool = False
    avol: float | None = None  # overrides the typical 398k (e.g. the datasheet minimum)

    def opamp(self) -> spice.OpAmpModel:
        """The op-amp model: MCP6002 figures (DR-19), or the same with Avol = 1e9 or `avol`."""
        if self.ideal_opamp:
            return spice.OpAmpModel(avol=IDEAL_AVOL)
        return spice.OpAmpModel(avol=self.avol) if self.avol else spice.OpAmpModel()

    def model_terms(self) -> tuple[float, float]:
        """The DR-28 model terms for these parts: open-loop gain and diode reverse current."""
        leak = IDEAL_DIODE_IS if self.ideal_diode else spice.DIODE_IS
        return self.opamp().avol, leak


def full_netlist(
    positions: Sequence[pos.Position],
    values: Values,
    inputs: Sequence[str],
    title: str,
    parts: Parts | None = None,
) -> spice.Netlist:
    """L1 and L2 with every fitted stage; `inputs` are the x1-x4 expressions (V from ref)."""
    if len(inputs) != network.N_INPUTS:
        raise ValueError(f"the network has {network.N_INPUTS} inputs")
    missing = sorted({p.id for p in positions} - set(values.ohms))
    if missing:
        raise ValueError(f"no value for {missing}")
    built = {p.opamp for p in positions}
    parts = parts or Parts()
    net = spice.Netlist(title, opamp=parts.opamp())
    if parts.ideal_diode:
        net.diode_model = IDEAL_DIODE
        net.directives.append(IDEAL_DIODE_MODEL)
    spice.supply(net, values.v5, values.ref_vos, values.div_top, values.div_bot)
    for row, expr in zip(network.INPUT_NAMES, inputs, strict=True):
        spice.input_row(net, row, expr)
    stages = [
        *((f"L1.{s}", "inv") for s in pos.L1_INVERTERS),
        *((f"L1.{s}", "hidden") for s in network.HIDDEN_NAMES),
        *((f"L2.{s}", "inv") for s in pos.L2_INVERTERS),
        *((f"L2.{s}", "output") for s in network.OUTPUT_NAMES),
    ]
    for stage, kind in stages:
        if stage not in built:
            continue
        rf, others = _stage_parts(positions, stage, values)
        name, vos = stage.split(".")[1], values.vos[stage]
        if kind == "inv":
            ((_, row, ra),) = others  # an inverter has Ra only (Q6)
            spice.inverter(net, stage, row, ra, rf, vos)
        elif kind == "hidden":
            spice.hidden_neuron(net, stage, name, rf, others, vos)
        else:
            spice.output_neuron(net, stage, name, rf, others, vos)
    return net
