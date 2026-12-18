"""LTspice netlists for S4 (Q14): op-amp halves, 1N4148s, resistors and sources, as text.

Nothing here runs LTspice or touches files (that is `kiris.ltspice`). Every node is a
lowercase name; voltages in a netlist are absolute (from GND), so ref is a node and an
input x (volts from ref, Q3) is a behavioural source at V(ref) + x.

The op-amp is LTspice's general-purpose `level2` model (UniversalOpAmp2.lib) set to the
MCP6002 datasheet figures, because the Microchip macro-model does not converge in
LTspice 17 (S4 report; owner, plan question 1). Its pins are (+), (-), V+, V-, out, and
its Vos sets the (-) input at (+) + Vos in closed loop, the sign Q6 uses.

Circuits follow Q6 and DR-12:
- hidden neuron: D1 anode on (-), cathode on the op-amp output; D2 anode on the output,
  cathode on h; Rf from h to (-); weights and bias into (-); (+) on ref.
- inverter: Ra from its row into (-), Rb from the output to (-), (+) on ref.
- ref: the 10k/10k divider from 5V, 10 uF across the lower half, buffered by a follower.
"""

import re
from dataclasses import dataclass, field

OPAMP_LIB = "sub/UniversalOpAmp2.lib"  # under LTspice's lib folder (LTSPICE_LIB)
DIODE_LIB = "cmp/standard.dio"
LIB_LINK = "lib"  # beside each netlist, a link to LTSPICE_LIB: no local path in the netlist
OPAMP_MODEL = "level2"
DIODE_MODEL = "1N4148"
DIODE_IS = 2.52e-9  # the library's 1N4148 (cmp/standard.dio): its reverse current, A
DIVIDER_OHMS = 10_000.0  # Q6: ref is 5V / 2 from a 10k/10k divider
DIVIDER_FARADS = 10e-6
SUPPLY_NODE = "vcc"
REF_NODE = "ref"
DIVIDER_NODE = "div"
GROUND = "0"

_NODE = re.compile(r"^[a-z][a-z0-9_]*$")
_ELEMENT = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class OpAmpModel:
    """`level2` parameters from the MCP6002 datasheet (typical values, 5 V supply)."""

    avol: float = 398e3  # open-loop gain 112 dB
    gbw: float = 1e6  # gain-bandwidth product, Hz
    slew: float = 0.6e6  # V/s
    ilimit: float = 23e-3  # output short-circuit current, A
    rail: float = 0.025  # rail-to-rail output: within 25 mV of each rail
    rin: float = 1e13  # common-mode input resistance, ohms

    def params(self, vos: float) -> str:
        """The instance parameters for an op-amp half with input offset `vos` (V)."""
        return (
            f"Avol={self.avol:g} GBW={self.gbw:g} Slew={self.slew:g} "
            f"ilimit={self.ilimit:g} rail={self.rail:g} Vos={vos:.9g} Rin={self.rin:g}"
        )


def node(name: str) -> str:
    """A SPICE node name: lowercase, dots and dashes as underscores; "0" is GND."""
    out = re.sub(r"[.\-]", "_", name.strip().lower())
    if out != GROUND and not _NODE.match(out):
        raise ValueError(f"{name!r} can't be a node name")
    return out


def minus_node(stage: str) -> str:
    """The (-) input node of op-amp half `stage` (e.g. "L1.h2")."""
    return node(f"{stage}_n")


def out_node(stage: str) -> str:
    """The output pin of op-amp half `stage`; a hidden neuron's pin is not h (D2 between)."""
    return node(f"{stage}_o")


@dataclass
class Netlist:
    """Lines of an LTspice netlist, built element by element."""

    title: str
    opamp: OpAmpModel = field(default_factory=OpAmpModel)
    diode_model: str = DIODE_MODEL
    elements: list[str] = field(default_factory=list)
    directives: list[str] = field(default_factory=list)
    _names: set[str] = field(default_factory=set)

    def _add(self, kind: str, name: str, rest: str) -> str:
        tail = re.sub(r"[.\-]", "_", name.strip().lower())
        if not _ELEMENT.match(tail):
            raise ValueError(f"{name!r} can't be an element name")
        ref = f"{kind}{tail}"
        if ref in self._names:
            raise ValueError(f"element {ref} is already in the netlist")
        self._names.add(ref)
        self.elements.append(f"{ref} {rest}")
        return ref

    def resistor(self, name: str, a: str, b: str, ohms: float) -> str:
        """A resistor of `ohms` between nodes a and b."""
        if not ohms > 0:
            raise ValueError(f"resistor {name}: {ohms} ohms")
        return self._add("R", name, f"{node(a)} {node(b)} {ohms:.9g}")

    def capacitor(self, name: str, a: str, b: str, farads: float) -> str:
        """A capacitor between nodes a and b."""
        return self._add("C", name, f"{node(a)} {node(b)} {farads:.9g}")

    def diode(self, name: str, anode: str, cathode: str) -> str:
        """A diode (the 1N4148 unless the netlist names another model) from anode to cathode."""
        return self._add("D", name, f"{node(anode)} {node(cathode)} {self.diode_model}")

    def voltage(self, name: str, plus: str, value: str) -> str:
        """An independent source from GND to `plus`: a value, or e.g. "PWL(...)"."""
        return self._add("V", name, f"{node(plus)} 0 {value}")

    def behavioural(self, name: str, plus: str, expr: str) -> str:
        """An ideal source from GND to `plus` at V = expr; it draws nothing from its inputs."""
        return self._add("B", name, f"{node(plus)} 0 V={expr}")

    def op_amp(self, name: str, plus: str, minus: str, out: str, vos: float) -> str:
        """One op-amp half on the supply, with input offset `vos` (V)."""
        pins = f"{node(plus)} {node(minus)} {SUPPLY_NODE} 0 {node(out)}"
        return self._add("X", name, f"{pins} {OPAMP_MODEL} {self.opamp.params(vos)}")

    def text(self) -> str:
        """The whole netlist; libraries are found through a `lib` link beside it (LIB_LINK)."""
        libs = [f'.lib "{LIB_LINK}/{lib}"' for lib in (OPAMP_LIB, DIODE_LIB)]
        # Double-precision raw values and no waveform compression: 0.1 mV checks on 2.5 V.
        options = [".options numdgt=15 plotwinsize=0"]
        body = [f"* {self.title}", *libs, *options, *self.elements, *self.directives, ".end"]
        return "\n".join(body) + "\n"


def supply(
    net: Netlist,
    v5: float,
    ref_vos: float = 0.0,
    div_top: float = DIVIDER_OHMS,
    div_bot: float = DIVIDER_OHMS,
) -> None:
    """5V, the ref divider with its capacitor, and the ref follower (Q6).

    The divider halves default to nominal; S5 passes the measured DIV pair.
    """
    net.voltage("5v", SUPPLY_NODE, f"{v5:.9g}")
    net.resistor("div_top", SUPPLY_NODE, DIVIDER_NODE, div_top)
    net.resistor("div_bot", DIVIDER_NODE, GROUND, div_bot)
    net.capacitor("div", DIVIDER_NODE, GROUND, DIVIDER_FARADS)
    net.op_amp("ref", DIVIDER_NODE, REF_NODE, REF_NODE, ref_vos)


def input_row(net: Netlist, row: str, expr: str) -> str:
    """Row `row` driven at V(ref) + expr: a DAC output, x in volts from ref (Q3, Q8)."""
    net.behavioural(f"in_{row}", row, f"V({REF_NODE})+({expr})")
    return node(row)


def hidden_neuron(
    net: Netlist, stage: str, h: str, rf: float, inputs: list[tuple[str, str, float]], vos: float
) -> None:
    """Q6 precision rectifier `stage` with output node h.

    `inputs` holds (position ID, source node, ohms) for each weight and bias resistor.
    """
    minus, out = minus_node(stage), out_node(stage)
    net.op_amp(stage, REF_NODE, minus, out, vos)
    net.diode(f"{stage}_d1", minus, out)  # Q6: D1 anode on (-), cathode on the output
    net.diode(f"{stage}_d2", out, h)  # Q6: D2 anode on the output, cathode on h
    net.resistor(f"{stage}.rf", h, minus, rf)
    for pid, source, ohms in inputs:
        net.resistor(pid, source, minus, ohms)


def output_neuron(
    net: Netlist, stage: str, y: str, rf: float, inputs: list[tuple[str, str, float]], vos: float
) -> None:
    """Q6 output neuron `stage`: an inverting summer with output node y, no diodes.

    `inputs` holds (position ID, source node, ohms) for each weight and bias resistor.
    """
    minus = minus_node(stage)
    net.op_amp(stage, REF_NODE, minus, y, vos)
    net.resistor(f"{stage}.rf", y, minus, rf)
    for pid, source, ohms in inputs:
        net.resistor(pid, source, minus, ohms)


def inverter(net: Netlist, stage: str, row: str, ra: float, rb: float, vos: float) -> str:
    """Q6 unity inverter `stage` of `row`; returns its output node (the inverted row)."""
    minus, out = minus_node(stage), node(stage.split(".")[-1])
    net.op_amp(stage, REF_NODE, minus, out, vos)
    net.resistor(f"{stage}.ra", row, minus, ra)
    net.resistor(f"{stage}.rb", out, minus, rb)
    return out


def virtual_ground_load(net: Netlist, pid: str, line: str, ohms: float) -> None:
    """A resistor from `line` to an op-amp (-) input that is not simulated, taken as ref.

    With ideal parts every (-) input sits at ref (Vos = 0); S5 simulates the whole net.
    """
    net.resistor(pid, line, REF_NODE, ohms)
