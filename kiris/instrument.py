"""The PC side of the instrument: the only module that opens the Uno's serial port.

AGENTS.md "Fake and real hardware": the real Uno is used only when a port is given
explicitly (`KIRIS_PORT` or `--port`); otherwise `open_instrument` returns the fake
(`FakeInstrument`, backed by `kiris.fake_firmware`). Both run the same link code.

Fail-safe handling (DR-16): the firmware sets every DAC to 2048 and prints `FAILSAFE`
3 s after the last command. Every measurement therefore sends its DAC setting and its
measure command back to back (`meas` and `jig` take the codes), and any `FAILSAFE`
read after the setting's `OK` and before the measurement's `END` raises
`FailsafeError` instead of silently re-applying the setting. A `FAILSAFE` at any other
time is logged and only updates the tracked DAC state. Every line sent and received
is kept in `log` with a local timestamp, for the run folder's `serial.log`.
"""

import fcntl
import termios
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

import serial

from kiris import protocol
from kiris.clock import local_now
from kiris.fake_firmware import FakeBench, FakeFirmware

LINE_TIMEOUT_S = 1.0  # one round takes about 35 ms; a second of silence is a fault
READY_TIMEOUT_S = 5.0  # opening the port resets the Uno; the bootloader takes ~1.6 s
DRAIN_S = 0.0  # non-blocking: collect lines already waiting (a FAILSAFE) before each command


class Transport(Protocol):
    """A line-based link to the Uno: the serial port, or `FakeFirmware`."""

    def write_line(self, line: str) -> None:
        """Send one command line (the newline is added by the transport)."""

    def read_line(self, timeout_s: float) -> str | None:
        """Return the next complete line without its ending, or None on timeout."""

    def close(self) -> None:
        """Release the link."""


class SerialTransport:
    """pyserial at 115200 baud, plain-text lines (Q13)."""

    def __init__(self, port: str, baud: int = protocol.BAUD) -> None:
        # pyserial ships no type information (mypy override in pyproject.toml).
        self._port: Any = serial.Serial(port, baud, timeout=LINE_TIMEOUT_S)
        # Exclusive use, as the Arduino Serial Monitor does: a second opener (an upload
        # by avrdude) gets "Resource busy" instead of resetting the Uno mid-run. A
        # mid-run upload garbled a command and stopped E1a_2026-12-11T15-52.
        fcntl.ioctl(self._port.fileno(), termios.TIOCEXCL)
        self._partial = b""

    def write_line(self, line: str) -> None:
        """Write one line and wait until it has left the PC."""
        self._port.write((line + "\n").encode("ascii"))
        self._port.flush()

    def read_line(self, timeout_s: float) -> str | None:
        """Read up to a newline; a partial line is kept for the next call."""
        self._port.timeout = timeout_s
        self._partial += bytes(self._port.readline())
        if not self._partial.endswith(b"\n"):
            return None
        text = self._partial.decode("ascii", errors="replace").rstrip("\r\n")
        self._partial = b""
        return text

    def close(self) -> None:
        """Close the port."""
        self._port.close()


class InstrumentError(RuntimeError):
    """The Uno did something the link can't continue from."""


class FirmwareError(InstrumentError):
    """The firmware replied `ERR <reason>`."""


class FailsafeError(InstrumentError):
    """A FAILSAFE came between a DAC setting and the end of its measurement."""


class LinkTimeoutError(InstrumentError):
    """No line from the Uno within the timeout."""


@dataclass(frozen=True)
class LogLine:
    """One line on the link: '>' sent by the PC, '<' received from the Uno."""

    time: datetime
    direction: Literal[">", "<"]
    text: str

    def format(self) -> str:
        """`<ISO time> <direction> <text>`, the serial.log line format."""
        return f"{self.time.isoformat(timespec='milliseconds')} {self.direction} {self.text}"


@dataclass(frozen=True)
class Measurement:
    """Every round of one MEAS or JIG, as raw codes, with the DAC codes it was taken at."""

    kind: Literal["MEAS", "JIG"]
    rounds: tuple[tuple[int, ...], ...]
    slow: int
    dac: dict[int, int] = field(default_factory=dict)


class Instrument:
    """Commands to the Uno over any `Transport`, with fail-safe checks and a full log."""

    is_fake = False

    def __init__(self, transport: Transport, now: Callable[[], datetime] = local_now) -> None:
        self.transport = transport
        self.log: list[LogLine] = []
        self.dac = dict.fromkeys(protocol.DAC_MUX_CHANNELS, protocol.DAC_MID)
        self.failsafes = 0
        self.ready: protocol.Ready | None = None
        self._now = now

    def close(self) -> None:
        """Close the link."""
        self.transport.close()

    # Low-level line handling
    def _read(self, timeout_s: float) -> protocol.Reply | None:
        text = self.transport.read_line(timeout_s)
        if text is None:
            return None
        self.log.append(LogLine(self._now(), "<", text))
        reply = protocol.parse_line(text)
        if isinstance(reply, protocol.Failsafe):
            self.failsafes += 1
            self.dac = dict.fromkeys(protocol.DAC_MUX_CHANNELS, protocol.DAC_MID)
        elif isinstance(reply, protocol.Ready) and self.ready is not None:
            raise InstrumentError("the Uno restarted (READY mid-session); DAC state lost")
        return reply

    def _send(self, command: str) -> None:
        while self._read(DRAIN_S) is not None:
            pass
        self.log.append(LogLine(self._now(), ">", command))
        self.transport.write_line(command)

    def _next(self, waiting_for: str) -> protocol.Reply:
        reply = self._read(LINE_TIMEOUT_S)
        if reply is None:
            raise LinkTimeoutError(f"no reply from the Uno while waiting for {waiting_for}")
        if isinstance(reply, protocol.Error):
            raise FirmwareError(reply.reason)
        return reply

    def _ok(self, command: str, name: str) -> None:
        self._send(command)
        while not (isinstance(reply := self._next(f"OK {name}"), protocol.Ok)):
            pass
        if reply.command != name:
            raise InstrumentError(f"expected OK {name}, got OK {reply.command}")

    # Commands
    def wait_ready(self, timeout_s: float = READY_TIMEOUT_S) -> protocol.Ready:
        """Wait for `READY` after opening the port (which resets the Uno)."""
        waited = 0.0
        while waited < timeout_s:
            reply = self._read(LINE_TIMEOUT_S)
            if reply is None:
                waited += LINE_TIMEOUT_S  # start-up noise lines don't use up the wait
            if isinstance(reply, protocol.Ready):
                self.ready = reply
                return reply
        raise LinkTimeoutError(f"no READY from the Uno within {timeout_s:.0f} s")

    def version(self) -> protocol.Version:
        """`VER`: the firmware's git hash and settings."""
        self._send(protocol.VER)
        while not isinstance(reply := self._next("VER"), protocol.Version):
            pass
        return reply

    def order(self, first_slot: int, discard: int) -> None:
        """`ORDER f d`: the slot-order diagnostic; lasts until the Uno resets."""
        self._ok(protocol.order_command(first_slot, discard), "ORDER")

    def ping(self) -> None:
        """`PING`: restarts the fail-safe timer (DR-16)."""
        self._ok(protocol.PING, "PING")

    def set(self, codes: tuple[int, int, int, int]) -> None:
        """`SET`: the x1-x4 DACs. Prefer `meas`, which measures right after."""
        self._ok(protocol.set_command(codes), "SET")
        self.dac.update(zip(protocol.INPUT_MUX_CHANNELS, codes, strict=True))

    def ch(self, channel: int, code: int) -> None:
        """`CH k v`: one DAC by mux channel. Prefer `jig`, which measures right after."""
        self._ok(protocol.ch_command(channel, code), "CH")
        self.dac[channel] = code

    def meas(self, rounds: int, codes: tuple[int, int, int, int]) -> Measurement:
        """Set x1-x4 and take `rounds` MEAS rounds straight away (12 codes each)."""
        self.set(codes)
        return self._measure("MEAS", rounds)

    def jig(self, rounds: int, code: int) -> Measurement:
        """Set the spare DAC (CH 6, DR-11) and take `rounds` JIG rounds straight away."""
        self.ch(protocol.SPARE_MUX_CHANNEL, code)
        return self._measure("JIG", rounds)

    def meas_spare(self, rounds: int, code: int) -> Measurement:
        """Set the spare DAC (CH 6) and take MEAS rounds straight away (Q11 C0 harness)."""
        self.ch(protocol.SPARE_MUX_CHANNEL, code)
        return self._measure("MEAS", rounds)

    def _measure(self, kind: Literal["MEAS", "JIG"], rounds: int) -> Measurement:
        failsafes_at_setting = self.failsafes
        command = protocol.meas_command(rounds) if kind == "MEAS" else protocol.jig_command(rounds)
        tag = "D" if kind == "MEAS" else "J"  # the parser checks each round's width
        self._send(command)
        collected: list[tuple[int, ...]] = []
        while True:
            reply = self._next(f"END {kind}")
            if isinstance(reply, protocol.Round) and reply.tag == tag:
                collected.append(reply.codes)
            elif isinstance(reply, protocol.End):
                break
        if reply.command != kind or reply.rounds != rounds or len(collected) != rounds:
            raise InstrumentError(
                f"{kind} {rounds}: got {len(collected)} rounds and END {reply.command} "
                f"{reply.rounds}"
            )
        if self.failsafes != failsafes_at_setting:
            raise FailsafeError(f"FAILSAFE during {kind} {rounds}: DACs were reset to 2048")
        return Measurement(kind, tuple(collected), reply.slow, dict(self.dac))


class FakeInstrument(Instrument):
    """An `Instrument` talking to `FakeFirmware` (circuit model plus simulated noise)."""

    is_fake = True

    def __init__(self, bench: FakeBench | None = None) -> None:
        self.firmware = FakeFirmware(bench)
        start = local_now()
        # Log times follow the fake's simulated clock, as the real link's follow the Uno.
        super().__init__(self.firmware, now=lambda: start + timedelta(seconds=self.firmware.time_s))


def open_instrument(port: str | None, bench: FakeBench | None = None) -> Instrument:
    """The real Uno on `port`, or the fake when port is None; waits for READY."""
    instrument = Instrument(SerialTransport(port)) if port else FakeInstrument(bench)
    instrument.wait_ready()
    return instrument
