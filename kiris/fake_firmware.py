"""A fake Uno that speaks the instrument firmware's text protocol, for tests and `make smoke`.

AGENTS.md "Fake and real hardware": agents work only against this. It answers the
same lines as `firmware/kirchhoff_iris` (Q13, DR-11, DR-16) on a simulated clock,
including `READY` at start-up, `ERR` replies, and the 3 s fail-safe that sets every
DAC to 2048 and prints `FAILSAFE` between any two lines. Because it imitates the
firmware rather than the `Instrument` class, the real link code runs unchanged
against it.

Node voltages come from the circuit model (`kiris.circuit.simulate`, Q6, DR-12) for
the boards present, and from the jig divider (Q7) when JIG is present. Default noise,
supply and jig values are the bench's (notebook 2026-12-11 12:15, firmware d2b8062):
VCC about 4.96 V, per-round ratio spread about 0.1%, jig bottom node about -13 counts.
Unwired ADS inputs float near 4,500 counts.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from kiris import circuit, paths, protocol, weights_file
from kiris import positions as pos
from kiris.convert import LSB_VOLTS, N_CHANNELS, FloatArray
from kiris.fake_neuron import BenchNeuron

BOARDS = frozenset({"IO", "L1", "L2", "JIG", "BENCH"})  # AGENTS.md hard rule 5
START_S = 1.6  # the Uno's bootloader runs before setup() prints READY
MEAS_ROUND_S = 0.035  # Q10: 4 conversions at 128 SPS plus serial time
JIG_ROUND_S = 0.026  # 3 conversions on ADS #3
JIG_CHANNELS = [8, 9, 10]  # Q7: ADS #3 A0-A2 (top, mid, bottom) in the Q10 channel order
N_DACS = len(protocol.DAC_MUX_CHANNELS)
DEFAULT_NEURON = BenchNeuron()  # frozen, so one shared default is safe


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
    adc_gain: tuple[float, ...] = (1.0,) * N_CHANNELS
    adc_offset_counts: tuple[float, ...] = (0.0,) * N_CHANNELS
    positions: tuple[pos.Position, ...] | None = None  # None: from weights.json
    params: circuit.CircuitParams | None = None  # None: ideal parts at this VCC
    firmware_git: str = "0000000"
    failsafe_s: float = 3.0
    error_after_rounds: int | None = None  # inject "ERR ADC read failed"
    seed: int = 0
    # "boards": as built; "e1a": x1-x4 DACs straight to ADS #1 A0-A3 (roadmap 3.5);
    # "c0": all 12 ADS inputs on the spare DAC (Q11 C0 harness); "bench": the BENCH
    # neuron on D (kiris.fake_neuron, roadmap 5.2 channel map).
    wiring: Literal["boards", "e1a", "c0", "bench"] = "boards"
    neuron: BenchNeuron = DEFAULT_NEURON
    dac_gain: tuple[float, ...] = (1.0,) * N_DACS  # per DAC, in DR-11 channel order
    dac_offset_volts: tuple[float, ...] = (0.0,) * N_DACS
    ripple: float = 0.0  # 60 Hz on the USB 5V, as a fraction; DAC outputs follow it (E0)
    ripple_hz: float = 60.0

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


def _model(bench: FakeBench) -> tuple[tuple[pos.Position, ...], circuit.CircuitParams]:
    positions = bench.positions
    if positions is None:
        model = weights_file.load(paths.WEIGHTS_JSON)
        positions = pos.build(model.network, model.masks)
    positions = pos.on_boards(positions, tuple(bench.boards & {"L1", "L2"}))
    params = bench.params or circuit.CircuitParams(
        ohms={p.id: p.ideal_ohms for p in positions},
        vos=dict.fromkeys(pos.OPAMPS, 0.0),
        v_ref=bench.vcc / 2,
        v_5v=bench.vcc,
    )
    return positions, params


class FakeFirmware:
    """A `kiris.instrument.Transport` that behaves like the Uno running d2b8062."""

    def __init__(self, bench: FakeBench | None = None) -> None:
        self.bench = bench or FakeBench()
        self.time_s = 0.0
        self.dac = dict.fromkeys(protocol.DAC_MUX_CHANNELS, protocol.DAC_MID)
        self.received: list[str] = []
        self._rng = np.random.default_rng(self.bench.seed)
        self._out: deque[tuple[float, str]] = deque()
        self._last_command_s = START_S
        self._busy_until = START_S
        self._failsafe_active = False
        self._first_slot = protocol.DEFAULT_FIRST_SLOT  # ORDER: back to 0 1 on reset (DR-27)
        self._discard = protocol.DEFAULT_DISCARD
        self._model = _model(self.bench) if self.bench.boards & {"L1", "L2"} else None
        self._out.append((START_S, f"READY {protocol.FIRMWARE_NAME} {self.bench.firmware_git}"))

    # Transport interface
    def write_line(self, line: str) -> None:
        """Run one command, as the firmware does when its newline arrives."""
        self._fire_failsafe(self.time_s)
        self.received.append(line)
        self._busy_until = self.time_s
        if self._run(line.strip()):
            # DR-16: the timer restarts when the command completes (after its last round)
            self._last_command_s = self._busy_until
            self._failsafe_active = False

    def read_line(self, timeout_s: float) -> str | None:
        """The next line within timeout_s of simulated time, or None."""
        deadline = self.time_s + timeout_s
        # The fail-safe can only fire before the next queued line if it is due first.
        self._fire_failsafe(min(deadline, self._out[0][0]) if self._out else deadline)
        if self._out and self._out[0][0] <= deadline:
            when, text = self._out.popleft()
            self.time_s = max(self.time_s, when)
            return text
        self.time_s = deadline
        return None

    def close(self) -> None:
        """Nothing to release."""

    def advance(self, seconds: float) -> None:
        """Let simulated time pass with no commands (an operator swapping a part)."""
        self.time_s += seconds

    # Firmware behaviour
    def _push(self, when: float, text: str) -> None:
        later = [item for item in self._out if item[0] > when]
        self._out = deque([item for item in self._out if item[0] <= when])
        self._out.append((when, text))
        self._out.extend(later)

    def _emit(self, text: str) -> None:
        self._push(self.time_s, text)

    def _fire_failsafe(self, until_s: float) -> None:
        fire_at = self._last_command_s + self.bench.failsafe_s
        if not self._failsafe_active and until_s > fire_at:
            self.dac = dict.fromkeys(protocol.DAC_MUX_CHANNELS, protocol.DAC_MID)
            self._failsafe_active = True
            self._push(fire_at, "FAILSAFE")

    def _run(self, line: str) -> bool:
        tokens = line.split()
        name, args = (tokens[0], tokens[1:]) if tokens else ("", [])
        handlers: dict[str, Callable[[list[str]], None]] = {
            "SET": self._set,
            "CH": self._ch,
            "MEAS": lambda a: self._measure(a, jig=False),
            "JIG": lambda a: self._measure(a, jig=True),
            "PING": lambda a: self._emit("ERR PING takes no arguments" if a else "OK PING"),
            "VER": lambda _a: self._emit(self._version()),
            "ORDER": self._order,
        }
        if name not in handlers:
            if name:
                self._emit("ERR unknown command")
            return False
        handlers[name](args)
        return True

    def _version(self) -> str:
        mux = ",".join(str(c) for c in protocol.DAC_MUX_CHANNELS)
        return (
            f"VER {protocol.FIRMWARE_NAME} {self.bench.firmware_git} i2c_hz=100000 gain=1 "
            f"sps=128 settle_ms=5 failsafe_ms={round(self.bench.failsafe_s * 1000)} "
            f"order={self._first_slot},{self._discard} dac_mux={mux}"
        )

    def _order(self, args: list[str]) -> None:
        values = self._unsigned(args, protocol.N_SLOTS - 1)
        if values is None or len(values) != 2 or values[1] > protocol.MAX_DISCARD:
            self._emit("ERR ORDER needs a first slot 0-3 and a discard count 0-3")
            return
        self._first_slot, self._discard = values
        self._emit("OK ORDER")

    @staticmethod
    def _unsigned(tokens: list[str], maximum: int) -> list[int] | None:
        if not all(t.isdigit() and int(t) <= maximum for t in tokens):
            return None
        return [int(t) for t in tokens]

    def _set(self, args: list[str]) -> None:
        codes = self._unsigned(args, protocol.DAC_MAX)
        if codes is None or len(codes) != len(protocol.INPUT_MUX_CHANNELS):
            self._emit("ERR SET needs 4 codes 0-4095")
            return
        for channel, code in zip(protocol.INPUT_MUX_CHANNELS, codes, strict=True):
            self.dac[channel] = code
        self._emit("OK SET")

    def _ch(self, args: list[str]) -> None:
        values = self._unsigned(args, protocol.DAC_MAX)
        if values is None or len(values) != 2 or values[0] > 7:
            self._emit("ERR CH needs a mux channel and a code 0-4095")
        elif values[0] not in self.dac:
            self._emit("ERR no DAC on that mux channel (DR-11: 0 1 4 5 6)")
        else:
            self.dac[values[0]] = values[1]
            self._emit("OK CH")

    def _measure(self, args: list[str], jig: bool) -> None:
        values = self._unsigned(args, protocol.MAX_ROUNDS)
        if values is None or len(values) != 1 or values[0] == 0:
            self._emit("ERR needs a round count 1-10000")
            return
        rounds = values[0]
        volts = self._jig_volts() if jig else self._node_volts()
        index = JIG_CHANNELS if jig else list(range(N_CHANNELS))
        driven = self._dac_driven(jig)
        round_s = JIG_ROUND_S if jig else MEAS_ROUND_S
        # Q10: a MEAS round converts channel k on all 3 chips at once, k = 0..3 in turn;
        # a JIG round converts A0, A1, A2 in turn. Each sees the ripple at its own time.
        n = 3 if jig else protocol.N_SLOTS
        position = (np.arange(n if jig else N_CHANNELS) % n - self._first_slot % n) % n
        slot = (position + self._discard) / (n + self._discard)  # ORDER moves each slot in time
        now = self.time_s  # lines appear as rounds finish; the reader's clock catches up
        for r in range(rounds):
            if self.bench.error_after_rounds is not None and r == self.bench.error_after_rounds:
                self._push(now, "ERR ADC read failed")
                self._busy_until = now
                return
            t = now + slot * round_s
            ripple = 1 + self.bench.ripple * np.sin(2 * np.pi * self.bench.ripple_hz * t)
            now += round_s
            codes = self._codes(volts * (1 + driven * (ripple - 1)), index)
            self._push(now, ("J " if jig else "D ") + " ".join(str(c) for c in codes))
        self._push(now, f"END {'JIG' if jig else 'MEAS'} {rounds} 0")
        self._busy_until = now

    def _dac_volts(self, channel: int) -> float:
        b = self.bench
        i = protocol.DAC_MUX_CHANNELS.index(channel)
        volts = b.vcc * b.dac_gain[i] * self.dac[channel] / 4096 + b.dac_offset_volts[i]
        return min(max(volts, 0.0), b.vcc)  # the output can't pass its rails

    def _dac_driven(self, jig: bool) -> FloatArray:
        """1 where a channel follows a DAC output (and so the supply ripple), else 0."""
        wiring = self.bench.wiring
        if jig:
            return np.array([1.0, 1.0, 0.0]) if wiring != "c0" else np.ones(3)
        mask = np.zeros(N_CHANNELS)
        if wiring == "c0":
            mask[:] = 1.0
        if wiring in ("e1a", "bench"):
            mask[:4] = 1.0
        if wiring != "c0" and "JIG" in self.bench.boards:
            mask[8:10] = 1.0
        return mask

    def _jig_volts(self) -> FloatArray:
        b = self.bench
        if b.wiring == "c0":
            return np.full(3, self._dac_volts(protocol.SPARE_MUX_CHANNEL))
        if "JIG" not in b.boards:
            return np.full(3, np.nan)
        top = self._dac_volts(protocol.SPARE_MUX_CHANNEL)
        ground = b.jig_ground_counts * LSB_VOLTS
        volts: FloatArray = np.asarray(
            [top, top * b.r_test / (b.r_gold + b.r_test), 0.0], dtype=np.float64
        )
        volts += ground
        return volts

    def _node_volts(self) -> FloatArray:
        volts = np.full(N_CHANNELS, np.nan)
        if self.bench.wiring == "c0":
            return np.full(N_CHANNELS, self._dac_volts(protocol.SPARE_MUX_CHANNEL))
        if self.bench.wiring == "e1a":
            volts[:4] = [self._dac_volts(c) for c in protocol.INPUT_MUX_CHANNELS]
        elif self.bench.wiring == "bench":
            volts[:4] = [self._dac_volts(c) for c in protocol.INPUT_MUX_CHANNELS]
            v_ref = self.bench.vcc / 2
            bench_nodes = self.bench.neuron.nodes(volts[:3] - v_ref)
            volts[[4, 5, 7, 11]] = [bench_nodes[k] for k in ("h", "div", "out")] + [0.0]
            volts[[4, 5, 7, 11]] += v_ref
        elif self._model is not None:
            positions, params = self._model
            x = np.array([[self._dac_volts(c) for c in protocol.INPUT_MUX_CHANNELS]]) - params.v_ref
            nodes = circuit.simulate(positions, params, x)
            volts[:4] = nodes.x[0] + params.v_ref
            volts[4:8] = nodes.h[0] + params.v_ref
            volts[8:11] = nodes.y[0] + params.v_ref
            volts[11] = params.v_ref
        if "JIG" in self.bench.boards:
            volts[8:11] = self._jig_volts()
        return volts

    def _codes(self, volts: FloatArray, index: list[int]) -> list[int]:
        b = self.bench
        gain = np.asarray(b.adc_gain)[index]
        offset = np.asarray(b.adc_offset_counts)[index]
        ideal = np.where(np.isnan(volts), b.floating_counts * LSB_VOLTS, volts) / LSB_VOLTS
        noisy = ideal * gain + offset + self._rng.normal(0.0, b.noise_counts, len(index))
        return [int(c) for c in np.clip(np.rint(noisy), -32768, 32767)]
