"""The L1 and L2 layouts: where each op-amp stage, part, link and lead goes (roadmap 6.1, 7.1).

Q12's neuron cell, adapted to the strip capacity of an 830 board:
- the (-) pin strip holds D1, Rf, the link to the extension strip and DR-32's (-) node
  lead; the bias joins the weights on the extension strip (same node, one more free hole);
- the extension strip holds the link and up to four weight or bias parts; a fifth goes
  on the (-) strip;
- each weight or bias runs from the extension strip to its own port strip, and a solid
  link brings its line to the port (Q12: bare leads never cross);
- a hidden neuron's h strip holds D2, Rf, its ADC lead and the wire on to L2.

MCP6002 pins (DIP-8, notch at the left column c): 1 OUTA e(c), 2 INA- e(c+1),
3 INA+ e(c+2), 4 VSS e(c+3); 8 VDD f(c), 7 OUTB f(c+1), 6 INB- f(c+2), 5 INB+ f(c+3).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from kiris import positions as pos
from kiris.board_map import Board, Hole, Item, MapError, Offboard, Rail

# DR-29 channel map: the board-E end of every ADC lead (notebook 2026-12-18, B3 lead map).
ADC_LEADS: dict[str, str] = {
    "x1": "E j18 (ADS #1 A0)",
    "x2": "E j19 (ADS #1 A1)",
    "x3": "E j20 (ADS #1 A2)",
    "x4": "E e4 (ADS #4 A0)",
    "h1": "E j30 (ADS #2 A0)",
    "h2": "E j31 (ADS #2 A1)",
    "h3": "E j32 (ADS #2 A2)",
    "h4": "E e3 (ADS #4 A1)",
    "y1": "E j42 (ADS #3 A0)",
    "y2": "E j43 (ADS #3 A1)",
    "y3": "E j44 (ADS #3 A2)",
}
REF_LEADS = ("E j21 (ADS #1 A3)", "E j33 (ADS #2 A3)", "E j45 (ADS #3 A3)", "E e1 (ADS #4 A3)")
MINUS_LEAD = "E e2 (ADS #4 A2)"  # DR-32: Vos at the (-) input, moved neuron by neuron
DAC_WIRES = {
    "x1": "E MCP-1 OUT (the x1 DAC wire, now at D j7)",
    "x2": "E MCP-2 OUT (the x2 DAC wire, now at D j5)",
    "x3": "E MCP-3 OUT (the x3 DAC wire, now at D j3)",
    "x4": "E MCP-4 OUT (new wire)",
}


@dataclass(frozen=True)
class Part:
    """What placement.csv says goes in a position: the parts and the value to expect."""

    parts: str
    ohms: str


def _part_label(pid: str, parts: Mapping[str, Part]) -> str:
    p = parts.get(pid)
    if p is None:
        return pid
    return f"{pid} [{p.parts}, {p.ohms} ohm]"


class Layout:
    """Builds one board: chips, then each stage's parts, links and leads."""

    def __init__(self, board: str, positions: tuple[pos.Position, ...], parts: Mapping[str, Part]):
        self.b = Board(board)
        self.positions = [p for p in positions if p.board == board]
        self.parts = parts
        self.n = 0

    def _id(self, kind: str) -> str:
        self.n += 1
        return f"{self.b.name}.{kind}{self.n}"

    def wire(
        self,
        a: Hole | Rail,
        b: Hole | Rail | Offboard,
        net: str,
        step: str,
        note: str = "",
        *,
        lead: bool = False,
        temporary: bool = False,
    ) -> None:
        self.b.add(
            Item(
                self._id("lead" if lead else "w"),
                "lead" if lead else "wire",
                note or net,
                (a, b),
                (net, net),
                step,
                note,
                temporary,
            )
        )

    def resistor(
        self, pid: str, a: Hole | Rail, b: Hole | Rail, na: str, nb: str, step: str
    ) -> None:
        self.b.add(
            Item(pid, "resistor", _part_label(pid, self.parts), (a, b), (na, nb), step, "tape flag")
        )

    # --- chips -------------------------------------------------------------------------

    def chip(self, name: str, c: int, step: str, nets: Mapping[int, str]) -> None:
        """Seat an MCP6002 at columns c..c+3 with its supply links and 100 nF (roadmap 6.4)."""
        pin_holes = {
            1: Hole("e", c),
            2: Hole("e", c + 1),
            3: Hole("e", c + 2),
            4: Hole("e", c + 3),
            8: Hole("f", c),
            7: Hole("f", c + 1),
            6: Hole("f", c + 2),
            5: Hole("f", c + 3),
        }
        all_nets = {4: "gnd", 8: "5v", **nets}
        order = sorted(pin_holes)
        self.b.add(
            Item(
                name,
                "chip",
                f"{name}: MCP6002, notch at column {c} (pin 1 = e{c})",
                tuple(pin_holes[k] for k in order),
                tuple(all_nets[k] for k in order),
                step,
            )
        )
        self.wire(
            self.b.hole(c + 3, "bottom", "gnd", "a"),
            Rail("A-", c + 3),
            "gnd",
            step,
            "VSS (pin 4) to GND",
        )
        self.wire(self.b.hole(c, "top", "5v", "j"), Rail("J+", c), "5v", step, "VDD (pin 8) to 5V")
        cap = self.b.hole(c, "top", "5v", "i")
        self.b.add(
            Item(
                self._id("c"),
                "capacitor",
                "100 nF, pin 8 to GND (same node as pin 4)",
                (cap, Rail("J-", c)),
                ("5v", "gnd"),
                step,
            )
        )

    @staticmethod
    def pins(half: str, c: int) -> tuple[int, int, int, str]:
        """(OUT, IN-, IN+) columns and the side of one half."""
        return (c, c + 1, c + 2, "bottom") if half == "A" else (c + 1, c + 2, c + 3, "top")

    def plus_to_ref(self, half: str, c: int, step: str) -> None:
        _, _, plus, side = self.pins(half, c)
        note = (
            "IN+ to ref"
            if side == "bottom"
            else "IN+ to ref: route past the chip's right end to the A+ rail"
        )
        self.wire(
            self.b.hole(plus, side, "ref"),
            Rail("A+", plus if side == "bottom" else plus + 1),
            "ref",
            step,
            note,
        )

    # --- stages ------------------------------------------------------------------------

    def follower(self, half: str, c: int, out_net: str, step: str, note: str) -> None:
        """A follower to ref (a spare half, DR-14): IN+ to ref, OUT linked to IN-."""
        out, minus, _, side = self.pins(half, c)
        self.plus_to_ref(half, c, step)
        self.wire(
            self.b.hole(out, side, out_net), self.b.hole(minus, side, out_net), out_net, step, note
        )

    def inverter(self, stage: str, half: str, c: int, line: str, header: int, step: str) -> None:
        """Unity inverter (Q6): Ra from the line header to IN-, Rb from IN- to OUT (bar line)."""
        out, minus, _, side = self.pins(half, c)
        mnet = f"{self.b.name}.{stage}.minus"
        self.plus_to_ref(half, c, step)
        self.b.claim(header, side, line)
        self.b.claim(out, side, stage)
        self.resistor(
            f"{self.b.name}.{stage}.ra",
            self.b.hole(header, side, line),
            self.b.hole(minus, side, mnet),
            line,
            mnet,
            step,
        )
        self.resistor(
            f"{self.b.name}.{stage}.rb",
            self.b.hole(minus, side, mnet),
            self.b.hole(out, side, stage),
            mnet,
            stage,
            step,
        )

    def neuron(self, stage: str, half: str, c: int, hidden: bool, steps: Mapping[str, str]) -> int:
        """A hidden rectifier or an output summer (Q6) with its extension and port strips.

        Returns the column after the last port. `steps` names the roadmap step for
        "rf", "diodes", "weights" and "lead".
        """
        out, minus, _, side = self.pins(half, c)
        name = self.b.name
        mnet, onet = f"{name}.{stage}.minus", (f"{name}.{stage}.out" if hidden else stage)
        self.plus_to_ref(half, c, steps["rf"])
        self.b.claim(minus, side, mnet)
        self.b.claim(out, side, onet)
        if hidden:
            h = c - 1
            self.b.claim(h, side, stage)
            self.resistor(
                f"{name}.{stage}.rf",
                self.b.hole(h, side, stage),
                self.b.hole(minus, side, mnet),
                stage,
                mnet,
                steps["rf"],
            )
            d1 = Item(
                f"{name}.{stage}.d1",
                "diode",
                "D1 1N4148: band (cathode) on the op-amp output",
                (self.b.hole(minus, side, mnet), self.b.hole(out, side, onet)),
                (mnet, onet),
                steps["diodes"],
                "anode on (-), band on OUT",
            )
            self.b.add(d1)
            d2 = Item(
                f"{name}.{stage}.d2",
                "diode",
                "D2 1N4148: band (cathode) on h",
                (self.b.hole(out, side, onet), self.b.hole(h, side, stage)),
                (onet, stage),
                steps["diodes"],
                "anode on OUT, band on h; in C1 a temporary jumper sits in these two holes instead",
            )
            self.b.add(d2)
        else:
            self.resistor(
                f"{name}.{stage}.rf",
                self.b.hole(out, side, onet),
                self.b.hole(minus, side, mnet),
                onet,
                mnet,
                steps["rf"],
            )
        ext = c + 4
        self.wire(
            self.b.hole(minus, side, mnet),
            self.b.hole(ext, side, mnet),
            mnet,
            steps["weights"],
            "link (-) strip to extension strip",
        )
        self.b.add(
            Item(
                self._id("lead"),
                "lead",
                "DR-32 (-) node lead, one neuron at a time",
                (self.b.hole(minus, side, mnet), Offboard(MINUS_LEAD, mnet)),
                (mnet, mnet),
                steps["lead"],
                temporary=True,
            )
        )
        port = c + 5
        for p in self.positions:
            if p.stage != stage or p.role not in (pos.Role.WEIGHT, pos.Role.BIAS):
                continue
            line = p.source  # Q6/DR-13: the weight's row, or gnd/5v for a bias
            free = [
                r
                for r in ("edcba" if side == "bottom" else "fghij")
                if Hole(r, ext) not in self.b.used
            ]
            if free:
                at, here = self.b.hole(ext, side, mnet), port
                port += 1
            else:
                # A fifth part: a second extension strip left of the chip, so its lead
                # doesn't run over the first strip's leads (Q12: bare leads never cross).
                ext2 = self._second_extension(c, side, mnet, minus, steps["weights"])
                at, here = self.b.hole(ext2, side, mnet), ext2 - 1
            self.b.claim(here, side, line)
            # Same row at both ends: each part lies flat along its own row (Q12: no crossings).
            self.resistor(
                p.id, at, self.b.hole(here, side, line, at.row), mnet, line, steps["weights"]
            )
            self.feed_port(line, here, side, steps["weights"])
        return port

    def _second_extension(self, c: int, side: str, mnet: str, minus: int, step: str) -> int:
        """The nearest free strip left of the chip, with a free port strip beside it."""
        for col in range(c - 1, 2, -1):
            if (col, side) in self.b.strip_net and self.b.strip_net[(col, side)] == mnet:
                return col
            if (col, side) not in self.b.strip_net and (col - 1, side) not in self.b.strip_net:
                self.wire(
                    self.b.hole(minus, side, mnet),
                    self.b.hole(col, side, mnet),
                    mnet,
                    step,
                    "link (-) strip to the second extension strip (insulated, over the chip)",
                )
                return col
        raise MapError(f"{self.b.name}: no room left of column {c} for a second extension strip")

    def feed_port(self, line: str, port: int, side: str, step: str) -> None:
        """Bring a weight's line to its port: from the line's header strip, or a rail for a bias."""
        if line in ("gnd", "5v"):
            rail = "J+" if line == "5v" else ("A-" if side == "bottom" else "J-")
            self.wire(
                self.b.hole(port, side, line), Rail(rail, port), line, step, f"bias port to {line}"
            )
            return
        src_col, src_side = self.headers[line]
        self.wire(
            self.b.hole(src_col, src_side, line),
            self.b.hole(port, side, line),
            line,
            step,
            f"{line} to its port",
        )

    headers: dict[str, tuple[int, str]]
