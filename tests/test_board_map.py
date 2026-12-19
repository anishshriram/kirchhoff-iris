"""Board maps for L1 and L2 (roadmap 6.1, 7.1; Q6, Q12, DR-29, DR-32)."""

from pathlib import Path

import numpy as np
import pytest

from kiris import paths, weights_file
from kiris import positions as pos
from kiris.board_layout import ADC_LEADS, MINUS_LEAD
from kiris.board_map import Board, Hole, Item, MapError, Offboard, Rail, check
from kiris.board_map_report import LAYOUT_DIR, parts_from_placement, to_csv
from kiris.board_plans import build, expected_nets

MODEL = weights_file.load(paths.WEIGHTS_JSON)
POSITIONS = pos.build(MODEL.network, MODEL.masks)
PARTS = parts_from_placement()


@pytest.fixture(scope="module", params=["L1", "L2"])
def board(request: pytest.FixtureRequest) -> Board:
    made: Board = build(request.param, POSITIONS, PARTS)
    return made


def _items(b: Board, kind: str) -> list[Item]:
    return [i for i in b.items if i.kind == kind]


def test_every_position_is_mapped_once(board: Board) -> None:
    wanted = sorted(p.id for p in POSITIONS if p.board == board.name)
    mapped = sorted(i.id for i in _items(board, "resistor") if i.id in pos.VALID_IDS)
    assert mapped == wanted


def test_weights_follow_the_sign_convention(board: Board) -> None:
    # Q6: w > 0 on the inverted row, w < 0 on the normal row; b > 0 to GND, b < 0 to 5V.
    net = MODEL.network
    layers = {
        "L1": (net.w1, net.b1, pos.HIDDEN_NAMES, pos.INPUT_NAMES),
        "L2": (net.w2, net.b2, pos.OUTPUT_NAMES, pos.HIDDEN_NAMES),
    }
    w, b, neurons, rows = layers[board.name]
    by_id = {i.id: i for i in _items(board, "resistor")}
    for j, n in enumerate(neurons):
        for k, row in enumerate(rows):
            if w[j, k] == 0:
                continue
            line = f"{row}bar" if w[j, k] > 0 else row
            assert set(by_id[f"{board.name}.{n}.{line}"].nets) == {f"{board.name}.{n}.minus", line}
        if b[j] != 0:
            supply = "gnd" if b[j] > 0 else "5v"
            assert supply in by_id[f"{board.name}.{n}.bias"].nets


def test_diodes_point_the_right_way() -> None:
    l1 = build("L1", POSITIONS, PARTS)
    for n in pos.HIDDEN_NAMES:
        d1 = next(i for i in l1.items if i.id == f"L1.{n}.d1")
        d2 = next(i for i in l1.items if i.id == f"L1.{n}.d2")
        assert d1.nets == (f"L1.{n}.minus", f"L1.{n}.out")  # Q6: anode on (-), band on OUT
        assert d2.nets == (f"L1.{n}.out", n)  # anode on OUT, band on h
    assert not _items(build("L2", POSITIONS, PARTS), "diode")  # outputs are plain summers


def test_weights_lie_flat_and_never_cross(board: Board) -> None:
    leads = {
        h
        for i in board.items
        if i.kind in ("resistor", "diode")
        for h in i.ends
        if isinstance(h, Hole)
    }
    for item in _items(board, "resistor"):
        if item.id not in pos.VALID_IDS or item.id.endswith((".rf", ".ra", ".rb")):
            continue
        a, b = item.ends
        assert isinstance(a, Hole) and isinstance(b, Hole)
        assert a.row == b.row, item.id
        lo, hi = sorted((a.col, b.col))
        between = {Hole(a.row, c) for c in range(lo + 1, hi)}
        assert not between & leads, f"{item.id} runs over {sorted(map(str, between & leads))}"


def test_chips_follow_the_mcp6002_pinout(board: Board) -> None:
    for chip in _items(board, "chip"):
        holes = [e for e in chip.ends if isinstance(e, Hole)]
        c = holes[0].col
        assert [str(h) for h in holes] == [
            f"e{c}",
            f"e{c + 1}",
            f"e{c + 2}",
            f"e{c + 3}",
            f"f{c + 3}",
            f"f{c + 2}",
            f"f{c + 1}",
            f"f{c}",
        ]
        assert chip.nets[3] == "gnd" and chip.nets[7] == "5v"  # pin 4 VSS, pin 8 VDD
        assert chip.nets[2] == "ref" or chip.nets[4] == "ref" or chip.id == "L1.chip1"


def test_adc_leads_follow_the_channel_map() -> None:
    l1, l2 = build("L1", POSITIONS, PARTS), build("L2", POSITIONS, PARTS)
    for b, nodes in (
        (l1, ("x1", "x2", "x3", "x4", "h1", "h2", "h3", "h4")),
        (l2, ("y1", "y2", "y3")),
    ):
        for node in nodes:
            ends = [
                i
                for i in b.items
                if any(isinstance(e, Offboard) and e.where == ADC_LEADS[node] for e in i.ends)
            ]
            assert len(ends) == 1 and ends[0].nets[0] == node, node
    minus_leads = [
        i
        for b in (l1, l2)
        for i in b.items
        if any(isinstance(e, Offboard) and e.where == MINUS_LEAD for e in i.ends)
    ]
    assert len(minus_leads) == 7 and all(
        i.temporary and i.nets[0].endswith(".minus") for i in minus_leads
    )


def test_check_finds_faults() -> None:
    b = Board("T")
    b.claim(5, "top", "x1")
    b.claim(6, "top", "x2")
    b.add(Item("T.w", "wire", "bad", (Hole("g", 5), Hole("g", 6)), ("x1", "x2"), "s"))
    with pytest.raises(MapError, match="a wire joins"):
        check(b, [])
    with pytest.raises(MapError, match="already used"):
        b.add(Item("T.w2", "wire", "", (Hole("g", 5), Rail("J+", 5)), ("x1", "x1"), "s"))
    with pytest.raises(MapError, match="carries x1"):
        b.claim(5, "top", "x3")
    full = Board("F")
    for r in "fghij":
        full.hole(9, "top", "n", r)
        full.add(Item(f"F.{r}", "lead", "", (Hole(r, 9), Offboard("E", "n")), ("n", "n"), "s"))
    with pytest.raises(MapError, match="full"):
        full.hole(9, "top", "n")
    wrong = Board("L1")
    wrong.claim(3, "top", "L1.h1.minus")
    wrong.claim(4, "top", "x2")
    wrong.add(
        Item(
            "L1.h1.x3bar", "resistor", "", (Hole("g", 3), Hole("g", 4)), ("L1.h1.minus", "x2"), "s"
        )
    )
    with pytest.raises(MapError, match="wrong nets"):
        check(wrong, [("L1.h1.x3bar", frozenset({"L1.h1.minus", "x3bar"}))])


def test_expected_nets_use_each_positions_line() -> None:
    nets = dict(expected_nets("L1", POSITIONS))
    assert nets["L1.x1bar.ra"] == {"L1.x1bar.minus", "x1"}
    assert nets["L1.x1bar.rb"] == {"L1.x1bar.minus", "x1bar"}
    assert nets["L1.h1.rf"] == {"L1.h1.minus", "h1"}
    assert np.isclose(len(nets), sum(p.board == "L1" for p in POSITIONS))


@pytest.mark.parametrize("name", ["L1", "L2"])
def test_committed_maps_are_up_to_date(name: str) -> None:
    written = Path(LAYOUT_DIR / f"{name}.csv")
    assert written.read_text() == to_csv(build(name, POSITIONS, PARTS)), "run make maps"


@pytest.mark.parametrize("name", ["L1", "L2"])
def test_power_comes_over_two_5v_and_two_gnd_wires(name: str) -> None:
    # Owner, 2026-12-19, after the D 5 V feed fault: two wires each, none shared.
    b = build(name, POSITIONS, PARTS)
    feeds = [
        i
        for i in b.items
        if any(isinstance(e, Offboard) and e.where.startswith("E A") for e in i.ends)
    ]
    assert sorted(i.nets[0] for i in feeds) == ["5v", "5v", "gnd", "gnd"]
