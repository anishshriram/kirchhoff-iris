"""A fake Uno that speaks the instrument firmware's text protocol, for tests and `make smoke`.

AGENTS.md "Fake and real hardware": agents work only against this. It answers the
same lines as `firmware/kirchhoff_iris` (Q13, DR-11, DR-16) on a simulated clock,
including `READY` at start-up, `ERR` replies, and the 3 s fail-safe that sets every
DAC to 2048 and prints `FAILSAFE` between any two lines. Because it imitates the
firmware rather than the `Instrument` class, the real link code runs unchanged
against it.

Node voltages and codes come from `kiris.fake_bench`, in the layout the bench sets:
`se3` (12 codes, Q10) or `diff4` (16 codes in wire order, DR-29). Default noise,
supply and jig values are the bench's (notebook 2026-12-11 12:15, firmware d2b8062):
VCC about 4.96 V, per-round ratio spread about 0.1%, jig bottom node about -13 counts.
Unwired ADS inputs float near 4,500 counts.
"""

from collections import deque
from collections.abc import Callable

import numpy as np

from kiris import channels, protocol
from kiris.fake_bench import (
    BOARDS,
    JIG_CHIP,
    JIG_NAMES,
    FakeBench,
    driven,
    jig_volts,
    meas_volts,
    node_volts,
    to_codes,
)
from kiris.fake_bench import model as bench_model

__all__ = ["BOARDS", "FakeBench", "FakeFirmware"]  # FakeBench lives in kiris.fake_bench

START_S = 1.6  # the Uno's bootloader runs before setup() prints READY
MEAS_ROUND_S = 0.035  # Q10: 4 conversions at 128 SPS plus serial time
JIG_ROUND_S = 0.026  # 3 conversions on ADS #3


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
        self._model = bench_model(self.bench) if self.bench.boards & {"L1", "L2"} else None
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
            + (f" adc={self.bench.adc}" if self.bench.adc != "se3" else "")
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
        bench = self.bench
        lay = bench.layout
        if jig:
            columns = [lay.index(n) for n in JIG_NAMES]
            signal = jig_volts(bench, self._dac_volts)
            minus = np.full(3, bench.chip_ground_volts[JIG_CHIP])
            slots = np.arange(3)
        else:
            columns = list(range(lay.width))
            signal, minus = meas_volts(bench, node_volts(bench, self._dac_volts, self._model))
            slots = np.asarray(lay.slot)
        follows = driven(bench, lay.names)[columns]
        round_s = JIG_ROUND_S if jig else MEAS_ROUND_S
        # Q10: a MEAS round converts slot k on every chip at once, k = 0..3 in turn;
        # a JIG round converts A0, A1, A2 in turn. Each sees the ripple at its own time.
        n = 3 if jig else protocol.N_SLOTS
        position = (slots - self._first_slot % n) % n
        slot = (position + self._discard) / (n + self._discard)  # ORDER moves each slot in time
        now = self.time_s  # lines appear as rounds finish; the reader's clock catches up
        for r in range(rounds):
            if bench.error_after_rounds is not None and r == bench.error_after_rounds:
                self._push(now, "ERR ADC read failed")
                self._busy_until = now
                return
            t = now + slot * round_s
            ripple = 1 + bench.ripple * np.sin(2 * np.pi * bench.ripple_hz * t)
            now += round_s
            noise = self._rng.normal(0.0, bench.noise_counts, len(columns))
            codes = to_codes(bench, signal * (1 + follows * (ripple - 1)), minus, columns, noise)
            if not jig:
                codes = channels.node_to_wire(codes, lay).tolist()
            self._push(now, ("J " if jig else "D ") + " ".join(str(c) for c in codes))
        self._push(now, f"END {'JIG' if jig else 'MEAS'} {rounds} 0")
        self._busy_until = now

    def _dac_volts(self, channel: int) -> float:
        b = self.bench
        i = protocol.DAC_MUX_CHANNELS.index(channel)
        volts = b.vcc * b.dac_gain[i] * self.dac[channel] / 4096 + b.dac_offset_volts[i]
        return min(max(volts, 0.0), b.vcc)  # the output can't pass its rails
