"""Breadboard maps: every hole a part, wire or lead uses on L1 and L2 (roadmap 6.1, 7.1).

Models an 830-point board (63 columns; rows a-e and f-j either side of the trench; four
rails) as strips, each one electrical node, and records which net every strip carries.
Parts and wires are placed hole by hole; `check` proves the map is the circuit: no hole
used twice, at most five holes per strip, a wire only joins two ends of one net, and
every resistor of the board's positions joins exactly the nets Q6 gives it.

Implements Q6 (circuit, sign convention), Q12 (neuron cell, rails, line headers,
position IDs on tape flags), DR-9 (solid links on L1/L2, lengths), DR-13 (IDs),
DR-29 (ADC leads), DR-32 (a hole for the (-) node lead on every summing node).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from kiris.positions import VALID_IDS

N_COLUMNS = 63  # 830-point board (hardware/bom.md: A and B are new 830s)
BOTTOM_ROWS = "abcde"  # A side; chip pins 1-4 sit in row e
TOP_ROWS = "fghij"  # J side; chip pins 5-8 sit in row f
HOLE_PITCH_MM = 2.54
TRENCH_MM = 7.62  # e to f is three pitches

# Q12: top rails 5V/GND, bottom rails ref/GND. Named as on boards D and E: the J-side
# rails are the top pair, the A-side rails the bottom pair.
RAIL_NETS = {"J+": "5v", "J-": "gnd", "A+": "ref", "A-": "gnd"}


class MapError(ValueError):
    """The map can't be built, or it doesn't match the circuit."""


@dataclass(frozen=True, order=True)
class Hole:
    """One hole in the grid, e.g. f12."""

    row: str
    col: int

    @property
    def side(self) -> str:
        return "bottom" if self.row in BOTTOM_ROWS else "top"

    def __str__(self) -> str:
        return f"{self.row}{self.col}"


@dataclass(frozen=True)
class Rail:
    """A rail hole, named by the rail and the column it sits beside, e.g. J+ at 12."""

    name: str
    col: int

    def __str__(self) -> str:
        return f"{self.name} rail at {self.col}"


@dataclass(frozen=True)
class Offboard:
    """An end that leaves the board: another board's hole, a module pin."""

    where: str
    net: str

    def __str__(self) -> str:
        return self.where


End = Hole | Rail | Offboard


@dataclass(frozen=True)
class Item:
    """One thing fitted: a chip, part, wire or lead, with its ends in order.

    For two-ended items `nets` holds the net of each end. `step` is the roadmap step
    that fits it; `temporary` marks leads and jumpers that come out again.
    """

    id: str
    kind: str  # chip, resistor, diode, capacitor, wire, lead
    label: str
    ends: tuple[End, ...]
    nets: tuple[str, ...]
    step: str
    note: str = ""
    temporary: bool = False

    @property
    def length_mm(self) -> float | None:
        """Straight-line span of a two-ended wire or lead on this board (DR-9 link length)."""
        if self.kind not in ("wire", "lead") or len(self.ends) != 2:
            return None
        a, b = self.ends
        if isinstance(a, Offboard) or isinstance(b, Offboard):
            return None
        return span_mm(a, b)


def _y_mm(end: Hole | Rail) -> float:
    """Vertical position from the J+ rail down, in mm (rails one pitch outside rows a, j)."""
    order = {"J+": -2, "J-": -1, "A-": 11, "A+": 12}
    if isinstance(end, Rail):
        index = order[end.name]
    else:
        index = TOP_ROWS[::-1].index(end.row) if end.side == "top" else 5 + "edcba".index(end.row)
    y = index * HOLE_PITCH_MM
    if (isinstance(end, Rail) and end.name in ("A-", "A+")) or (
        isinstance(end, Hole) and end.side == "bottom"
    ):
        y += TRENCH_MM - HOLE_PITCH_MM
    return y


def span_mm(a: Hole | Rail, b: Hole | Rail) -> float:
    """Manhattan span between two ends, the length a solid link needs (DR-9)."""
    return abs(a.col - b.col) * HOLE_PITCH_MM + abs(_y_mm(a) - _y_mm(b))


@dataclass
class Board:
    """One breadboard being mapped: strip nets, used holes and items, in fitting order."""

    name: str
    strip_net: dict[tuple[int, str], str] = field(default_factory=dict)
    used: dict[Hole, str] = field(default_factory=dict)
    items: list[Item] = field(default_factory=list)

    def claim(self, col: int, side: str, net: str) -> None:
        """Give a strip its net; refuse a strip already carrying another net."""
        if not 1 <= col <= N_COLUMNS:
            raise MapError(f"{self.name}: column {col} is off the board")
        key = (col, side)
        held = self.strip_net.setdefault(key, net)
        if held != net:
            raise MapError(f"{self.name}: strip {col} {side} carries {held}, not {net}")

    def hole(self, col: int, side: str, net: str, row: str | None = None) -> Hole:
        """A free hole on a strip (a named row, or the free one nearest the trench)."""
        self.claim(col, side, net)
        rows = row or ("edcba" if side == "bottom" else TOP_ROWS)
        for r in rows:
            h = Hole(r, col)
            if h not in self.used:
                return h
        raise MapError(f"{self.name}: strip {col} {side} ({net}) is full")

    def add(self, item: Item) -> Item:
        """Fit an item: its holes become used and must sit on strips of its nets."""
        if len(item.ends) != len(item.nets):
            raise MapError(f"{item.id}: {len(item.ends)} ends but {len(item.nets)} nets")
        for end, net in zip(item.ends, item.nets, strict=True):
            if isinstance(end, Hole):
                if end in self.used:
                    raise MapError(f"{item.id}: {end} is already used by {self.used[end]}")
                self.claim(end.col, end.side, net)
                self.used[end] = item.id
        self.items.append(item)
        return item

    def net_of(self, end: End) -> str:
        """The net an end sits on."""
        if isinstance(end, Hole):
            return self.strip_net[(end.col, end.side)]
        if isinstance(end, Rail):
            return RAIL_NETS[end.name]
        return end.net


def check(board: Board, expected: Iterable[tuple[str, frozenset[str]]]) -> None:
    """Prove the map against the circuit; raise MapError with every problem found.

    `expected` gives each resistor's position ID and the two nets Q6 puts it between.
    """
    problems: list[str] = []
    per_strip: dict[tuple[int, str], int] = {}
    for h in board.used:
        per_strip[(h.col, h.side)] = per_strip.get((h.col, h.side), 0) + 1
    problems += [f"strip {c} {s} has {n} holes in use" for (c, s), n in per_strip.items() if n > 5]
    for item in board.items:
        found = [board.net_of(e) for e in item.ends]
        if found != list(item.nets):
            problems.append(f"{item.id}: ends sit on {found}, expected {list(item.nets)}")
        if item.kind in ("wire", "lead") and len(set(item.nets)) != 1:
            problems.append(f"{item.id}: a {item.kind} joins {sorted(set(item.nets))}")
    resistors = {i.id: frozenset(i.nets) for i in board.items if i.kind == "resistor"}
    for pid, nets in expected:
        if pid not in resistors:
            problems.append(f"{pid}: not on the map")
        elif resistors.pop(pid) != nets:
            problems.append(f"{pid}: joins the wrong nets (expected {sorted(nets)})")
    problems += [
        f"{pid}: on the map but not a position here" for pid in resistors if pid in VALID_IDS
    ]
    if problems:
        raise MapError(f"{board.name} map: " + "; ".join(problems))
