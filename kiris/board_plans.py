"""The two boards as built, step by step: L1 on board A, L2 on board B (roadmap 6.1-6.8, 7.1-7.5).

Column plan (830 board, 63 columns; chip notch columns):
- L1: ref chip at 3 (buffer on half B from the divider, spare follower on half A),
  inverters at 10 (x1bar A, x2bar B) and 16 (x3bar A, x4bar B), hidden neurons at 24
  (h1 A, h2 B) and 35 (h3 A, h4 B).
- L2: inverters at 4 (h1bar A, h2bar B) and 10 (h3bar A, h4bar B), outputs at 18
  (y1 A, y2 B) and 29 (y3 A, spare follower B).
Power from E by two 5 V wires and two GND wires (owner, 2026-12-19; the D feed fault
of 2026-12-18).
"""

from __future__ import annotations

from collections.abc import Mapping

from kiris import positions as pos
from kiris.board_layout import ADC_LEADS, DAC_WIRES, REF_LEADS, Layout, Part
from kiris.board_map import Board, Hole, Item, Offboard, Rail, check

L1_INVERTERS = (
    ("x1bar", "A", 10, "x1", 9),
    ("x2bar", "B", 10, "x2", 14),
    ("x3bar", "A", 16, "x3", 15),
    ("x4bar", "B", 16, "x4", 20),
)
L1_HIDDEN = (("h1", "A", 24), ("h2", "B", 24), ("h3", "A", 35), ("h4", "B", 35))
L2_INVERTERS = (
    ("h1bar", "A", 4, "h1", 3),
    ("h2bar", "B", 4, "h2", 8),
    ("h3bar", "A", 10, "h3", 9),
    ("h4bar", "B", 10, "h4", 14),
)
L2_OUTPUTS = (("y1", "A", 18), ("y2", "B", 18), ("y3", "A", 29))
BORROWED = "E j42/j43/j44 (ADS #3 A0-A2), borrowed from the jig"


def _side(half: str) -> str:
    return "bottom" if half == "A" else "top"


def _power(lay: Layout, step: str, ref_from: str | None) -> None:
    """Rails (Q12): two 5 V and two GND wires from E, GND rails joined, bulk cap."""
    for col in (1, 2):
        lay.wire(
            Rail("J+", col), Offboard("E A+ rail (5V)", "5v"), "5v", step, "5V from E (two wires)"
        )
    for col in (1, 2):  # owner, 2026-12-19: two GND wires as well as two 5 V wires
        lay.wire(
            Rail("J-", col),
            Offboard("E A- rail (GND)", "gnd"),
            "gnd",
            step,
            "GND from E (two wires)",
        )
    lay.wire(
        Rail("J-", 63),
        Rail("A-", 63),
        "gnd",
        step,
        "join the GND rails (bridge any centre split too)",
    )
    lay.b.add(
        Item(
            lay._id("c"),
            "capacitor",
            "47-100 uF electrolytic, + on 5V",
            (Rail("J+", 4), Rail("J-", 4)),
            ("5v", "gnd"),
            step,
        )
    )
    if ref_from:
        lay.wire(Rail("A+", 1), Offboard(ref_from, "ref"), "ref", step, "ref from L1")


def _chip_nets(stages: tuple[tuple[str, str, str], ...], board: str) -> dict[int, str]:
    """Pin nets of a chip from (half, kind, stage); kind: inv, hidden, summer or follower."""
    nets: dict[int, str] = {}
    for half, kind, stage in stages:
        out, minus, plus = (1, 2, 3) if half == "A" else (7, 6, 5)
        nets[plus] = "ref"
        nets[minus] = f"{board}.{stage}.minus" if kind != "follower" else stage
        nets[out] = {"inv": stage, "hidden": f"{board}.{stage}.out", "summer": stage}.get(
            kind, stage
        )
    return nets


def l1(positions: tuple[pos.Position, ...], parts: Mapping[str, Part]) -> Board:
    """L1 on board A, fitted in roadmap order (6.2 rails to 6.8 leads)."""
    lay = Layout("L1", positions, parts)
    _power(lay, "6.2", None)
    # 6.3 reference: divider into the half-B buffer; the buffer drives the A+ ref rail.
    lay.chip(
        "L1.chip1",
        3,
        "6.3",
        {1: "L1.spare", 2: "L1.spare", 3: "ref", 5: "L1.refdiv", 6: "ref", 7: "ref"},
    )
    div = 6
    lay.b.add(
        Item(
            "L1.refdiv.top",
            "resistor",
            "ref divider top (matched pair, finish-day plan #29/#34)",
            (Rail("J+", div), lay.b.hole(div, "top", "L1.refdiv")),
            ("5v", "L1.refdiv"),
            "6.3",
            "tape flag",
        )
    )
    lay.b.add(
        Item(
            "L1.refdiv.bottom",
            "resistor",
            "ref divider bottom (the other of the pair)",
            (lay.b.hole(div, "top", "L1.refdiv"), Rail("J-", div + 1)),
            ("L1.refdiv", "gnd"),
            "6.3",
            "tape flag",
        )
    )
    lay.b.add(
        Item(
            lay._id("c"),
            "capacitor",
            "10 uF electrolytic across the lower resistor, + on the divider",
            (lay.b.hole(div, "top", "L1.refdiv"), Rail("J-", div)),
            ("L1.refdiv", "gnd"),
            "6.3",
        )
    )
    lay.wire(
        lay.b.hole(4, "top", "ref"),
        lay.b.hole(5, "top", "ref"),
        "ref",
        "6.3",
        "buffer OUT (pin 7) to IN- (pin 6)",
    )
    lay.wire(
        lay.b.hole(4, "top", "ref"),
        Rail("A+", 2),
        "ref",
        "6.3",
        "buffer OUT to the A+ ref rail: route left of the chip",
    )
    lay.follower("A", 3, "L1.spare", "6.3", "spare follower (DR-14): OUT (pin 1) to IN- (pin 2)")
    lay.b.add(
        Item(
            lay._id("lead"),
            "lead",
            "C3: divider midpoint",
            (lay.b.hole(div, "top", "L1.refdiv"), Offboard(BORROWED, "L1.refdiv")),
            ("L1.refdiv", "L1.refdiv"),
            "6.3",
            "borrow one jig channel, back on the jig after C3",
            True,
        )
    )
    lay.b.add(
        Item(
            lay._id("lead"),
            "lead",
            "C3: buffered ref",
            (lay.b.hole(4, "top", "ref"), Offboard(BORROWED, "ref")),
            ("ref", "ref"),
            "6.3",
            "borrow one jig channel, back on the jig after C3",
            True,
        )
    )
    for k, where in enumerate(REF_LEADS):
        lay.wire(
            Rail("A+", 58 + k),
            Offboard(where, "ref"),
            "ref",
            "6.3",
            f"ADC ref lead (DR-29): {where}",
            lead=True,
        )
    # 6.4 chips 2-5 with 100 nF; Rf and the h leads go in with the hidden neurons below.
    lay.chip(
        "L1.chip2", 10, "6.4", _chip_nets((("A", "inv", "x1bar"), ("B", "inv", "x2bar")), "L1")
    )
    lay.chip(
        "L1.chip3", 16, "6.4", _chip_nets((("A", "inv", "x3bar"), ("B", "inv", "x4bar")), "L1")
    )
    lay.chip(
        "L1.chip4", 24, "6.4", _chip_nets((("A", "hidden", "h1"), ("B", "hidden", "h2")), "L1")
    )
    lay.chip(
        "L1.chip5", 35, "6.4", _chip_nets((("A", "hidden", "h3"), ("B", "hidden", "h4")), "L1")
    )
    # 6.5 inverters, DAC wires and readbacks; the bar lines' headers are the OUT strips.
    lay.headers = {}
    for stage, half, c, line, header in L1_INVERTERS:
        side = _side(half)
        out = lay.pins(half, c)[0]
        lay.headers[line] = (header, side)
        lay.headers[stage] = (out, side)
        lay.inverter(stage, half, c, line, header, "6.5")
        lay.wire(
            lay.b.hole(header, side, line),
            Offboard(DAC_WIRES[line], line),
            line,
            "6.5",
            f"{line} DAC wire",
        )
        lay.wire(
            lay.b.hole(header, side, line),
            Offboard(ADC_LEADS[line], line),
            line,
            "6.5",
            f"{line} readback: {ADC_LEADS[line]}",
            lead=True,
        )
        lay.b.add(
            Item(
                lay._id("lead"),
                "lead",
                f"C2: {stage}",
                (lay.b.hole(out, side, stage), Offboard(BORROWED, stage)),
                (stage, stage),
                "6.5",
                "jig off for C2 (owner), back before 6.7",
                True,
            )
        )
    # 6.4 Rf and h leads, 6.7 diodes and weights, 6.8 DR-32 (-) lead.
    steps = {"rf": "6.4", "diodes": "6.7", "weights": "6.7", "lead": "6.8"}
    for stage, half, c in L1_HIDDEN:
        side = _side(half)
        lay.neuron(stage, half, c, True, steps)
        lay.wire(
            lay.b.hole(c - 1, side, stage),
            Offboard(ADC_LEADS[stage], stage),
            stage,
            "6.4",
            f"{stage} readback: {ADC_LEADS[stage]}",
            lead=True,
        )
        lay.wire(
            lay.b.hole(c - 1, side, stage),
            Offboard(f"L2 {stage} header", stage),
            stage,
            "7.3",
            f"{stage} on to L2",
        )
    return lay.b


def l2(positions: tuple[pos.Position, ...], parts: Mapping[str, Part]) -> Board:
    """L2 on board B, fitted in roadmap order (7.1 rails to 7.5 weights and y leads)."""
    lay = Layout("L2", positions, parts)
    _power(lay, "7.1", "L1 A+ rail (ref)")
    lay.chip("L2.chip1", 4, "7.2", _chip_nets((("A", "inv", "h1bar"), ("B", "inv", "h2bar")), "L2"))
    lay.chip(
        "L2.chip2", 10, "7.2", _chip_nets((("A", "inv", "h3bar"), ("B", "inv", "h4bar")), "L2")
    )
    lay.chip(
        "L2.chip3", 18, "7.2", _chip_nets((("A", "summer", "y1"), ("B", "summer", "y2")), "L2")
    )
    lay.chip(
        "L2.chip4",
        29,
        "7.2",
        _chip_nets((("A", "summer", "y3"), ("B", "follower", "L2.spare")), "L2"),
    )
    lay.follower("B", 29, "L2.spare", "7.2", "spare follower (DR-14): OUT (pin 7) to IN- (pin 6)")
    lay.headers = {}
    for stage, half, c, line, header in L2_INVERTERS:
        side = _side(half)
        out = lay.pins(half, c)[0]
        lay.headers[line] = (header, side)
        lay.headers[stage] = (out, side)
        lay.inverter(stage, half, c, line, header, "7.3")
        lay.wire(
            lay.b.hole(header, side, line),
            Offboard(f"L1 {line} strip", line),
            line,
            "7.3",
            f"{line} from L1",
        )
        lay.b.add(
            Item(
                lay._id("lead"),
                "lead",
                f"C5: {stage}",
                (lay.b.hole(out, side, stage), Offboard(BORROWED, stage)),
                (stage, stage),
                "7.3",
                "y channels on the bar lines, 3 at a time",
                True,
            )
        )
    steps = {"rf": "7.2", "diodes": "7.2", "weights": "7.5", "lead": "7.5"}
    for stage, half, c in L2_OUTPUTS:
        side = _side(half)
        lay.neuron(stage, half, c, False, steps)
        out = lay.pins(half, c)[0]
        lay.wire(
            lay.b.hole(out, side, stage),
            Offboard(ADC_LEADS[stage], stage),
            stage,
            "7.2",
            f"{stage} on {ADC_LEADS[stage]}: borrowed for C1-L2, permanent from 7.5",
            lead=True,
        )
    return lay.b


def expected_nets(
    board: str, positions: tuple[pos.Position, ...]
) -> list[tuple[str, frozenset[str]]]:
    """Q6: the two nets each resistor joins. Weights and biases: (-) and their line;
    Rf: h (hidden) or y (output) and (-); inverters: line and (-), (-) and the bar line.
    """
    out: list[tuple[str, frozenset[str]]] = []
    for p in positions:
        if p.board != board:
            continue
        minus = f"{board}.{p.stage}.minus"
        out.append((p.id, frozenset({minus, p.source})))
    return out


def build(board: str, positions: tuple[pos.Position, ...], parts: Mapping[str, Part]) -> Board:
    """Build and check one board's map."""
    made = l1(positions, parts) if board == "L1" else l2(positions, parts)
    check(made, expected_nets(board, positions))
    return made


def holes_of(board: Board, item_id: str) -> tuple[Hole, ...]:
    """The holes an item uses, for placement.csv's rows column."""
    for item in board.items:
        if item.id == item_id:
            return tuple(e for e in item.ends if isinstance(e, Hole))
    return ()
