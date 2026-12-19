"""Write the L1 and L2 board maps: a CSV of every item and a printable HTML grid (roadmap 6.1, 7.1).

Reads `data/model/weights.json` (positions) and `data/build/placement.csv` (parts and
values); writes `hardware/layout/<board>.csv` and `<board>.html`. Run with
`python -m kiris.board_map_report` (`make maps`).
"""

from __future__ import annotations

import csv
import html
import io
from collections import defaultdict
from pathlib import Path

from kiris import paths, placement, weights_file
from kiris import positions as pos
from kiris.board_layout import Part
from kiris.board_map import BOTTOM_ROWS, TOP_ROWS, Board, Hole, Item, Rail
from kiris.board_plans import build

LAYOUT_DIR = paths.REPO_ROOT / "hardware" / "layout"
STEP_TITLES = {
    "6.2": "Rails and power",
    "6.3": "Reference (C3)",
    "6.4": "Chips, Rf, h leads (C1-L1)",
    "6.5": "Input inverters, DAC wires, readbacks (C2)",
    "6.7": "Diodes and weights, one neuron at a time",
    "6.8": "(-) node lead for Vos (DR-32), moved neuron by neuron",
    "7.1": "Rails, power, ref from L1",
    "7.2": "Chips, Rf, y leads (C1-L2)",
    "7.3": "Hidden inverters, h lines from L1 (C5)",
    "7.5": "L2 weights and biases, one neuron at a time",
}
COLOURS = {
    "chip": "#d9d9d9",
    "resistor": "#f6d58e",
    "diode": "#f4a6a6",
    "capacitor": "#a9cdf0",
    "wire": "#b8e0b0",
    "lead": "#d7b8f0",
}


def parts_from_placement(path: Path = paths.PLACEMENT_CSV) -> dict[str, Part]:
    """Parts and the value to expect per position: measured if the jig has it, else nominal."""
    out: dict[str, Part] = {}
    for row in placement.read(path):
        value = row.measured_ohms or row.nominal_ohms
        out[row.position_id] = Part(row.parts, f"{float(value):.0f}" if value else "?")
    return out


def _tag(item: Item, end_index: int) -> str:
    """A short label for one hole in the grid."""
    if item.kind == "chip":
        return (
            f"{item.id.split('.')[-1].replace('chip', 'U')}.{[1, 2, 3, 4, 5, 6, 7, 8][end_index]}"
        )
    if item.kind == "resistor":
        return item.id.split(".", 1)[1]
    if item.kind == "diode":
        return item.id.split(".", 1)[1]
    return item.id.split(".", 1)[1]


def to_csv(board: Board) -> str:
    """One line per item, in fitting order."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["step", "item", "kind", "label", "ends", "nets", "length_mm", "temporary", "note"])
    for item in sorted(board.items, key=lambda i: i.step):
        length = item.length_mm
        w.writerow(
            [
                item.step,
                item.id,
                item.kind,
                item.label,
                " ; ".join(str(e) for e in item.ends),
                " ; ".join(dict.fromkeys(item.nets)),
                "" if length is None else f"{length:.0f}",
                "yes" if item.temporary else "",
                item.note,
            ]
        )
    return buf.getvalue()


def _cell(tag_colour: tuple[str, str]) -> str:
    tag, colour = tag_colour
    return f"<td style='background:{colour}'>{html.escape(tag)}</td>"


def _grid(board: Board) -> str:
    last = max(c for c, _ in board.strip_net) + 2
    cells: dict[Hole, tuple[str, str]] = {}
    rails: dict[tuple[str, int], list[str]] = defaultdict(list)
    for item in board.items:
        for k, end in enumerate(item.ends):
            if isinstance(end, Hole):
                cells[end] = (_tag(item, k), COLOURS[item.kind])
            elif isinstance(end, Rail):
                rails[(end.name, end.col)].append(_tag(item, k))
    rows: list[str] = []

    def rail_row(name: str) -> None:
        tds = "".join(
            f"<td class='rail'>{html.escape(' '.join(rails.get((name, c), [])))}</td>"
            for c in range(1, last + 1)
        )
        rows.append(f"<tr><th>{name}</th>{tds}</tr>")

    def net_row(side: str) -> None:
        tds = "".join(
            f"<td class='net'>{html.escape(board.strip_net.get((c, side), ''))}</td>"
            for c in range(1, last + 1)
        )
        rows.append(f"<tr><th>net</th>{tds}</tr>")

    header = "".join(f"<th>{c}</th>" for c in range(1, last + 1))
    rows.append(f"<tr><th></th>{header}</tr>")
    rail_row("J+")
    rail_row("J-")
    for r in TOP_ROWS[::-1]:
        tds = "".join(
            _cell(cells[Hole(r, c)]) if Hole(r, c) in cells else "<td></td>"
            for c in range(1, last + 1)
        )
        rows.append(f"<tr><th>{r}</th>{tds}</tr>")
    net_row("top")
    rows.append(f"<tr class='trench'><th></th><td colspan='{last}'>trench</td></tr>")
    net_row("bottom")
    for r in BOTTOM_ROWS[::-1]:
        tds = "".join(
            _cell(cells[Hole(r, c)]) if Hole(r, c) in cells else "<td></td>"
            for c in range(1, last + 1)
        )
        rows.append(f"<tr><th>{r}</th>{tds}</tr>")
    rail_row("A-")
    rail_row("A+")
    rows.append(f"<tr><th></th>{header}</tr>")
    return "<table class='grid'>" + "".join(rows) + "</table>"


def to_html(board: Board, title: str) -> str:
    """A printable page: the hole grid, then every item grouped by roadmap step."""
    steps: dict[str, list[Item]] = defaultdict(list)
    for item in board.items:
        steps[item.step].append(item)
    lists = []
    for step in sorted(steps):
        lis = []
        for item in steps[step]:
            length = item.length_mm
            extra = f", about {length:.0f} mm" if length is not None else ""
            temp = " <b>(temporary)</b>" if item.temporary else ""
            ends = (
                " &rarr; ".join(html.escape(str(e)) for e in item.ends)
                if item.kind != "chip"
                else "pins 1-4 e, 5-8 f"
            )
            note = f" <i>{html.escape(item.note)}</i>" if item.note else ""
            lis.append(
                f"<li><span class='k' style='background:{COLOURS[item.kind]}'>{item.kind}</span> "
                f"<b>{html.escape(item.id)}</b>: {html.escape(item.label)}; "
                f"{ends}{extra}{temp}{note}</li>"
            )
        lists.append(
            f"<h3>{step} {html.escape(STEP_TITLES.get(step, ''))}</h3><ul>{''.join(lis)}</ul>"
        )
    style = (
        "body{font-family:sans-serif;font-size:10px} .grid{border-collapse:collapse} "
        ".grid td,.grid th{border:1px solid #999;min-width:26px;height:18px;"
        "text-align:center;font-size:7px;padding:0} "
        ".rail{background:#f3f3f3} .net{color:#555;font-size:6px} "
        ".trench td{background:#555;color:#fff} "
        ".k{padding:0 3px} li{margin:1px 0} @page{size:landscape;margin:8mm}"
    )
    legend = (
        "Rails as on boards D and E: J+ 5V, J- GND (top pair), A- GND, A+ ref (bottom pair). "
        "Chip notch at the left (pin 1 in row e). "
        "Every resistor carries its position ID on a tape flag (Q12). "
        "Wire lengths are straight spans for solid links (DR-9); add bends."
    )
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<style>{style}</style></head><body><h1>{html.escape(title)}</h1><p>{legend}</p>"
        f"{_grid(board)}{''.join(lists)}</body></html>\n"
    )


def main(out: Path = LAYOUT_DIR) -> int:
    """Build, check and write both boards' maps."""
    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    parts = parts_from_placement()
    out.mkdir(parents=True, exist_ok=True)
    for name, title in (("L1", "L1 on board A: hole map"), ("L2", "L2 on board B: hole map")):
        board = build(name, positions, parts)
        (out / f"{name}.csv").write_text(to_csv(board))
        (out / f"{name}.html").write_text(to_html(board, title))
        print(
            f"maps: {name}: {len(board.items)} items, {len(board.used)} holes -> {out / name}.html"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
