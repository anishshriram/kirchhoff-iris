"""The instrument firmware's serial protocol: command formatting and reply parsing.

Pure functions only; the serial port itself lives in `kiris.instrument`. The
firmware (Q13, DR-11, DR-16) speaks plain-text lines at 115200 baud:

- `SET c1 c2 c3 c4` -> `OK SET`; `CH k v` -> `OK CH`; `PING` -> `OK PING`
- `MEAS n` -> n x `D <codes>`, then `END MEAS n slow`: 12 codes from the 3-chip
  single-ended firmware (Q10), 16 from the 4-chip differential one (DR-29); the
  order of each is in `kiris.channels`, and VER's `adc` key names the layout
- `ORDER f d` -> `OK ORDER` (slot-order diagnostic, DR-27)
- `JIG n` -> n x `J <3 codes>` (ADS #3 A0-A2: top, mid, bottom), `END JIG n slow`
- `VER` -> `VER kirchhoff_iris <git> key=value ...` (no `adc` key means se3)
- `READY kirchhoff_iris <git>` at start-up, `ERR <reason>` on any error, and
  `FAILSAFE` (or `FAILSAFE ERR ...`) whenever the 3 s fail-safe fires, between any
  two lines.

The Uno returns raw codes only (Q13); nothing here converts them.
"""

import re
from dataclasses import dataclass
from typing import Literal, TypeAlias

from kiris import channels

FIRMWARE_NAME = "kirchhoff_iris"
BAUD = 115200
N_MEAS_CODES = channels.SE3.width  # Q10: 3 ADS1115 x 4 channels (old firmware)
MEAS_WIDTHS = frozenset(channels.WIDTHS)  # 12 (se3) or 16 (DR-29 diff4)
N_JIG_CODES = 3  # Q7: top, middle, bottom on ADS #3 A0-A2
DAC_MID = 2048  # Q8: power-up and fail-safe code
DAC_MAX = 4095
INPUT_MUX_CHANNELS = (0, 1, 4, 5)  # DR-11: x1-x4
SPARE_MUX_CHANNEL = 6  # DR-11: JIG excitation and C0 source
DAC_MUX_CHANNELS = (*INPUT_MUX_CHANNELS, SPARE_MUX_CHANNEL)
MAX_ROUNDS = 10_000  # firmware limit for MEAS n and JIG n
N_SLOTS = 4  # Q10, DR-29: four conversion slots per MEAS round
MAX_DISCARD = 3  # ORDER: conversions thrown away at each round start (firmware limit)
DEFAULT_FIRST_SLOT = 0
DEFAULT_DISCARD = 1  # DR-27: the firmware throws the first conversion of each round away
_INT16 = (-32768, 32767)


class ProtocolError(ValueError):
    """A command argument the firmware would reject, or a malformed reply."""


@dataclass(frozen=True)
class Ready:
    """`READY kirchhoff_iris <git>`: the Uno has just started (opening the port resets it)."""

    git: str


@dataclass(frozen=True)
class Version:
    """`VER kirchhoff_iris <git> key=value ...`: the build and its settings."""

    git: str
    settings: dict[str, str]
    line: str

    @property
    def layout(self) -> channels.Layout:
        """The ADC layout this firmware's MEAS rounds use (DR-29); no `adc` key: se3."""
        return channels.layout(self.settings.get("adc"))


@dataclass(frozen=True)
class Ok:
    """`OK <command>`."""

    command: str


@dataclass(frozen=True)
class Round:
    """One measurement round: tag "D" (12 or 16 codes, wire order) or "J" (3 codes)."""

    tag: Literal["D", "J"]
    codes: tuple[int, ...]


@dataclass(frozen=True)
class End:
    """`END MEAS n slow` or `END JIG n slow`; slow counts polled conversions (DR-16)."""

    command: Literal["MEAS", "JIG"]
    rounds: int
    slow: int


@dataclass(frozen=True)
class Error:
    """`ERR <reason>`."""

    reason: str


@dataclass(frozen=True)
class Failsafe:
    """`FAILSAFE`: every DAC is back at 2048. ok is False if a DAC write failed."""

    ok: bool


@dataclass(frozen=True)
class Unknown:
    """Any other line (start-up noise, a garbled byte); logged, never acted on."""

    line: str


Reply: TypeAlias = Ready | Version | Ok | Round | End | Error | Failsafe | Unknown

_GIT = r"[0-9a-f]{7,40}(?:-dirty)?|unknown"
_READY = re.compile(rf"^READY {FIRMWARE_NAME} ({_GIT})$")
_VER = re.compile(rf"^VER {FIRMWARE_NAME} ({_GIT})((?: \S+=\S+)*)$")
_INT = re.compile(r"^-?\d+$")


def _ints(tokens: list[str]) -> tuple[int, ...] | None:
    if not all(_INT.match(t) for t in tokens):
        return None
    values = tuple(int(t) for t in tokens)
    if any(not _INT16[0] <= v <= _INT16[1] for v in values):
        return None
    return values


def _round(tag: Literal["D", "J"], tokens: list[str], counts: frozenset[int]) -> Reply | None:
    codes = _ints(tokens)
    if codes is None or len(codes) not in counts:
        return None
    return Round(tag, codes)


def _end(tokens: list[str]) -> Reply | None:
    if len(tokens) != 3 or tokens[0] not in ("MEAS", "JIG"):
        return None
    numbers = _ints(tokens[1:])
    if numbers is None or numbers[0] < 1 or numbers[1] < 0:
        return None
    command: Literal["MEAS", "JIG"] = "MEAS" if tokens[0] == "MEAS" else "JIG"
    return End(command, numbers[0], numbers[1])


def _version(line: str) -> Reply | None:
    match = _VER.match(line)
    if match is None:
        return None
    pairs = (item.split("=", 1) for item in match.group(2).split())
    return Version(match.group(1), {k: v for k, v in pairs}, line)


def parse_line(line: str) -> Reply:
    """Parse one line from the Uno (without its line ending) into a typed reply."""
    text = line.strip()
    tokens = text.split()
    head, rest = (tokens[0], tokens[1:]) if tokens else ("", [])
    parsed: Reply | None = None
    if head == "D":
        parsed = _round("D", rest, MEAS_WIDTHS)
    elif head == "J":
        parsed = _round("J", rest, frozenset({N_JIG_CODES}))
    elif head == "END":
        parsed = _end(rest)
    elif head == "OK" and len(rest) == 1:
        parsed = Ok(rest[0])
    elif head == "ERR":
        parsed = Error(" ".join(rest))
    elif head == "FAILSAFE":
        parsed = Failsafe(ok=not rest)
    elif head == "READY":
        match = _READY.match(text)
        parsed = Ready(match.group(1)) if match else None
    elif head == "VER":
        parsed = _version(text)
    return parsed if parsed is not None else Unknown(line)


def _code(value: int) -> int:
    if not 0 <= value <= DAC_MAX:
        raise ProtocolError(f"DAC code {value} outside 0-{DAC_MAX}")
    return value


def _rounds(n: int) -> int:
    if not 1 <= n <= MAX_ROUNDS:
        raise ProtocolError(f"round count {n} outside 1-{MAX_ROUNDS}")
    return n


def set_command(codes: tuple[int, int, int, int]) -> str:
    """`SET c1 c2 c3 c4` for the x1-x4 DACs."""
    if len(codes) != len(INPUT_MUX_CHANNELS):
        raise ProtocolError(f"SET needs {len(INPUT_MUX_CHANNELS)} codes, got {len(codes)}")
    return "SET " + " ".join(str(_code(c)) for c in codes)


def ch_command(channel: int, code: int) -> str:
    """`CH k v`: one DAC by mux channel (DR-11: 0, 1, 4, 5, 6; the spare is 6)."""
    if channel not in DAC_MUX_CHANNELS:
        raise ProtocolError(f"no DAC on mux channel {channel} (DR-11: {DAC_MUX_CHANNELS})")
    return f"CH {channel} {_code(code)}"


def meas_command(rounds: int) -> str:
    """`MEAS n`."""
    return f"MEAS {_rounds(rounds)}"


def jig_command(rounds: int) -> str:
    """`JIG n`."""
    return f"JIG {_rounds(rounds)}"


def order_command(first_slot: int, discard: int) -> str:
    """`ORDER f d`: rounds start at slot f, after d thrown-away conversions (diagnostic).

    Output order never changes; the Uno returns to `ORDER 0 1` (DR-27) on every reset.
    """
    if not 0 <= first_slot < N_SLOTS:
        raise ProtocolError(f"first slot {first_slot} outside 0-{N_SLOTS - 1}")
    if not 0 <= discard <= MAX_DISCARD:
        raise ProtocolError(f"discard count {discard} outside 0-{MAX_DISCARD}")
    return f"ORDER {first_slot} {discard}"


PING = "PING"
VER = "VER"
