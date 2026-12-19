"""What the fake Uno's ADCs see: the fake bench, its node voltages and the codes they give.

Used by `kiris.fake_firmware`. Node voltages come from the circuit model
(`kiris.circuit.simulate`, Q6, DR-12) for the boards present, from the jig divider
(Q7) when JIG is present, and from the DACs for the E1a, C0 and BENCH wirings.

Two ADC layouts (`kiris.channels`): `se3` (Q10, firmware up to aef6a65) reads every
input single-ended on 3 chips; `diff4` (DR-29) reads each signal against ref on its
chip's own A3 and each chip's A3 single-ended. `chip_ground_volts` puts each chip's
ground off the true ground: it shifts every single-ended code of that chip and
cancels in the differential ones, which is the point of DR-29.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from kiris import channels, circuit, paths, protocol, weights_file
from kiris import positions as pos
from kiris.convert import LSB_VOLTS, FloatArray
from kiris.fake_neuron import DIODE_DROP, BenchNeuron
from kiris.network import HIDDEN_NAMES, Nodes

BOARDS = frozenset({"IO", "L1", "L2", "JIG", "BENCH"})  # AGENTS.md hard rule 5
N_DACS = len(protocol.DAC_MUX_CHANNELS)
N_CHIPS = channels.N_REFS
JIG_CHIP = 2  # Q7: ADS #3 A0-A2 (top, mid, bottom)
JIG_NAMES = ("y1", "y2", "y3")  # the node-order columns the jig shares (Q10, DR-29)
DEFAULT_NEURON = BenchNeuron()  # frozen, so one shared default is safe
Wiring = Literal["boards", "e1a", "c0", "bench"]
# Columns an L1 probe can borrow: ADS #3 (y, before L2) and ADS #4 A2 (spare, DR-32).
PROBE_COLUMNS = ("y1", "y2", "y3", "spare")


@dataclass(frozen=True)
class FakeBench:
    """What is on the fake bench, and how it misbehaves."""

    boards: frozenset[str] = frozenset({"IO", "JIG"})
    vcc: float = 4.96  # notebook 2026-12-11: top 24,220 counts at CH 6 2500
    noise_counts: float = 5.0  # gives the bench's ~0.1% per-round jig ratio spread
    floating_counts: int = 4500  # unwired ADS inputs (notebook 2026-12-11)
    r_gold: float = 9965.0  # GOLD 9.96-9.97 kOhm on the meter
    r_test: float = 10_000.0
    jig_ground_counts: int = -13  # bottom node offset; cancels in the ratio
    # "se3": the 3-chip firmware on the bench until ADS #4 is wired; "diff4": DR-29.
    adc: channels.LayoutName = channels.DEFAULT_LAYOUT
    # Per channel in the layout's node order; None: 1 and 0 on every channel.
    adc_gain: tuple[float, ...] | None = None
    adc_offset_counts: tuple[float, ...] | None = None
    chip_ground_volts: tuple[float, ...] = (0.0,) * N_CHIPS  # ADS #1-#4
    positions: tuple[pos.Position, ...] | None = None  # None: from weights.json
    params: circuit.CircuitParams | None = None  # None: ideal parts at this VCC
    firmware_git: str = "0000000"
    failsafe_s: float = 3.0
    error_after_rounds: int | None = None  # inject "ERR ADC read failed"
    seed: int = 0
    # "boards": as built; "e1a": x1-x4 DACs straight to ADS #1 A0-A3 (roadmap 3.5);
    # "c0": every signal input on the spare DAC (Q11 C0 harness; diff4 puts the A3s on
    # ref, DR-29); "bench": the BENCH neuron on D (kiris.fake_neuron, roadmap 5.2).
    wiring: Wiring = "boards"
    neuron: BenchNeuron = DEFAULT_NEURON
    dac_gain: tuple[float, ...] = (1.0,) * N_DACS  # per DAC, in DR-11 channel order
    dac_offset_volts: tuple[float, ...] = (0.0,) * N_DACS
    ripple: float = 0.0  # 60 Hz on the USB 5V, as a fraction; DAC outputs follow it (E0)
    ripple_hz: float = 60.0
    # (column, node) leads on L1 nodes no fixed channel reads: "x1bar"-"x4bar" (C2,
    # roadmap 6.5), "h2.minus" (DR-32) and "h2.out" (the op-amp output, C4).
    probes: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        unknown = self.boards - BOARDS
        if unknown or "IO" not in self.boards:
            raise ValueError(f"boards must include IO and be from {sorted(BOARDS)}")
        if {"JIG", "L2"} <= self.boards:
            raise ValueError("JIG and L2 both use ADS #3 A0-A2 (Q7, Q10)")
        if self.wiring != "boards" and self.boards & {"L1", "L2"}:
            raise ValueError("the E1a, C0 and BENCH wirings replace L1/L2 on the ADS inputs")
        if (self.wiring == "bench") != ("BENCH" in self.boards):
            raise ValueError('BENCH needs wiring="bench", and that wiring needs BENCH')
        if len(self.dac_gain) != N_DACS or len(self.dac_offset_volts) != N_DACS:
            raise ValueError(f"dac_gain and dac_offset_volts need {N_DACS} values")
        width = self.layout.width
        for name in ("adc_gain", "adc_offset_counts"):
            given = getattr(self, name)
            if given is not None and len(given) != width:
                raise ValueError(f"{name} needs {width} values for the {self.adc} layout")
        if len(self.chip_ground_volts) != N_CHIPS:
            raise ValueError(f"chip_ground_volts needs {N_CHIPS} values")
        if self.adc == "diff4" and self.wiring == "e1a":
            raise ValueError("E1a wires x4 to ADS #1 A3, which DR-29 gives to ref")
        self._check_probes()

    def _check_probes(self) -> None:
        if not self.probes:
            return
        if self.wiring != "boards" or "L1" not in self.boards or "L2" in self.boards:
            raise ValueError("probes read L1 nodes: boards wiring, L1 present, L2 absent")
        columns = [c for c, _ in self.probes]
        if len(set(columns)) != len(columns) or not set(columns) <= set(PROBE_COLUMNS):
            raise ValueError(f"probe columns must be distinct and from {PROBE_COLUMNS}")
        if "JIG" in self.boards and set(columns) & set(JIG_NAMES):
            raise ValueError("the jig holds ADS #3 A0-A2 (Q7)")
        if self.adc != "diff4" and "spare" in columns:
            raise ValueError("only diff4 has the spare column (DR-29)")
        for _, node in self.probes:
            probe_kind(node)

    @property
    def layout(self) -> channels.Layout:
        """The ADC layout of this bench's firmware."""
        return channels.layout(self.adc)

    def gains(self) -> FloatArray:
        """ADC gain per node-order channel."""
        return np.asarray(self.adc_gain or (1.0,) * self.layout.width, dtype=np.float64)

    def offsets(self) -> FloatArray:
        """ADC offset in counts per node-order channel."""
        return np.asarray(self.adc_offset_counts or (0.0,) * self.layout.width, dtype=np.float64)


def model(bench: FakeBench) -> tuple[tuple[pos.Position, ...], circuit.CircuitParams]:
    """The positions on the boards present, and the circuit parameters to simulate them."""
    positions = bench.positions
    if positions is None:
        loaded = weights_file.load(paths.WEIGHTS_JSON)
        positions = pos.build(loaded.network, loaded.masks)
    positions = pos.on_boards(positions, tuple(bench.boards & {"L1", "L2"}))
    params = bench.params or circuit.CircuitParams(
        ohms={p.id: p.ideal_ohms for p in positions},
        vos=dict.fromkeys(pos.OPAMPS, 0.0),
        v_ref=bench.vcc / 2,
        v_5v=bench.vcc,
    )
    return positions, params


def probe_kind(node: str) -> tuple[str, int]:
    """("xbar", input index) for "x3bar"; ("minus" or "out", neuron index) for "h2.minus"."""
    for i, name in enumerate(pos.L1_INVERTERS):
        if node == name:
            return "xbar", i
    hidden, _, part = node.partition(".")
    if part in ("minus", "out") and hidden in HIDDEN_NAMES:
        return part, HIDDEN_NAMES.index(hidden)
    raise ValueError(f"unknown probe node {node!r}")


def probe_volts(node: str, sim: Nodes, params: circuit.CircuitParams) -> float:
    """A probed L1 node relative to ref, from the simulated nodes (one input row).

    An ideal loop holds the (-) node at Vos whether D2 or D1 closes it (Q6); the output
    sits a diode drop above h when on and below the (-) node when off (as kiris.fake_neuron).
    """
    kind, i = probe_kind(node)
    if kind == "xbar":
        return float(sim.xbar[0, i])
    vos = params.vos[f"L1.{HIDDEN_NAMES[i]}"]
    if kind == "minus":
        return vos
    h, z = float(sim.h[0, i]), float(sim.z[0, i])
    return h + DIODE_DROP if z >= h else vos - DIODE_DROP


def jig_volts(bench: FakeBench, dac: Callable[[int], float]) -> FloatArray:
    """Absolute top, mid and bottom volts of the jig (Q7); NaN without the jig."""
    if bench.wiring == "c0":
        return np.full(3, dac(protocol.SPARE_MUX_CHANNEL))
    if "JIG" not in bench.boards:
        return np.full(3, np.nan)
    top = dac(protocol.SPARE_MUX_CHANNEL)
    volts: FloatArray = np.asarray(
        [top, top * bench.r_test / (bench.r_gold + bench.r_test), 0.0], dtype=np.float64
    )
    return volts + bench.jig_ground_counts * LSB_VOLTS


def node_volts(
    bench: FakeBench,
    dac: Callable[[int], float],
    simulated: tuple[tuple[pos.Position, ...], circuit.CircuitParams] | None,
) -> dict[str, float]:
    """Absolute volts of every named node an ADS input can see; NaN where unwired."""
    names = (*channels.SE3.names, "spare")
    nodes = dict.fromkeys(names, float("nan"))
    inputs = [dac(c) for c in protocol.INPUT_MUX_CHANNELS]
    if bench.wiring == "c0":
        nodes = dict.fromkeys(names, dac(protocol.SPARE_MUX_CHANNEL))
        if bench.adc == "diff4":
            nodes["ref"] = bench.vcc / 2  # DR-29: C0 puts every A3 on the ref node
        return nodes
    if bench.wiring in ("e1a", "bench"):
        nodes.update(zip(("x1", "x2", "x3", "x4"), inputs, strict=True))
    if bench.wiring == "bench":
        v_ref = bench.vcc / 2
        bench_nodes = bench.neuron.nodes(np.asarray(inputs[:3]) - v_ref)
        # kiris.experiments.bench: roadmap 5.2's map (se3), or DIV on ADS #4 A2 and the
        # op-amp output on ADS #2 A1 (diff4, DR-29).
        div, out = ("spare", "h2") if bench.adc == "diff4" else ("h2", "h4")
        for name, key in (("h1", "h"), (div, "div"), (out, "out")):
            nodes[name] = bench_nodes[key] + v_ref
        nodes["ref"] = v_ref
    elif simulated is not None:
        positions, params = simulated
        x = np.array([inputs]) - params.v_ref
        sim = circuit.simulate(positions, params, x)
        values = [*sim.x[0], *sim.h[0], *sim.y[0]]
        nodes.update({n: float(v) + params.v_ref for n, v in zip(names[:11], values, strict=True)})
        nodes["ref"] = params.v_ref
        for column, node in bench.probes:
            nodes[column] = probe_volts(node, sim, params) + params.v_ref
    if "JIG" in bench.boards:
        nodes.update(zip(JIG_NAMES, jig_volts(bench, dac).tolist(), strict=True))
    return nodes


def driven(bench: FakeBench, names: tuple[str, ...]) -> FloatArray:
    """1 for each node-order channel that follows a DAC output (and so the ripple), else 0."""
    follows: set[str] = set()
    if bench.wiring == "c0":
        follows = set(names) - set(channels.REF_NAMES)  # se3 C0 puts "ref" on the DAC too
    if bench.wiring in ("e1a", "bench"):
        follows |= {"x1", "x2", "x3", "x4"}
    if bench.wiring != "c0" and "JIG" in bench.boards:
        follows |= {"y1", "y2"}  # top and mid follow the spare DAC
    return np.array([1.0 if n in follows else 0.0 for n in names])


def meas_volts(bench: FakeBench, nodes: dict[str, float]) -> tuple[FloatArray, FloatArray]:
    """Per node-order channel: the input's absolute volts, and what the chip subtracts.

    se3 and single-ended refs subtract the chip's ground; diff4 signals subtract the
    chip's A3, which is ref (DR-29).
    """
    lay = bench.layout
    ground = np.asarray(bench.chip_ground_volts)[list(lay.chip)]
    signal = np.array([nodes["ref" if n.startswith("ref") else n] for n in lay.names])
    differential = np.array([lay.name == "diff4" and s < 3 for s in lay.slot])
    minus = np.where(differential, nodes["ref"], ground)
    return signal, minus


def to_codes(
    bench: FakeBench, signal: FloatArray, minus: FloatArray, columns: list[int], noise: FloatArray
) -> list[int]:
    """Raw codes for absolute input volts less what the chip subtracts, with noise."""
    floating = bench.floating_counts * LSB_VOLTS
    volts = np.where(np.isnan(signal), floating, signal) - np.where(
        np.isnan(minus), floating, minus
    )
    ideal = volts / LSB_VOLTS
    noisy = ideal * bench.gains()[columns] + bench.offsets()[columns] + noise
    return [int(c) for c in np.clip(np.rint(noisy), -32768, 32767)]
