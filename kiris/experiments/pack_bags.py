"""Fixed pack bags and the placement rows they fill (Q7, DR-13, DR-21; roadmap 4.3).

Once the parts are in their tape bags, a re-measure updates a part's value but never
moves it to another bag (owner, 2026-12-17). `data/build/pack_bags.json` records the
bags as the first selection made them; with it present the selection keeps them, takes
each part's latest reading, and still checks the pair limit. Placement rows filled by
`pack select` are rewritten only for parts with a later reading (`--update-placement`).
"""

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from statistics import median

from kiris import paths, placement
from kiris.experiments import pack
from kiris.experiments.pack import Assignment, PackError, Reading, Selection

BAGS_FILE = paths.DATA_DIR / "build" / "pack_bags.json"
PACK_RUN_PREFIX = "Pack_"


def layout() -> list[tuple[str, str | None]]:
    """Every bag label and its position ID, in the order `pack.select` assigns them."""
    bags: list[tuple[str, str | None]] = [("DIV", None), ("DIV", None)]
    for inverter in pack.INVERTER_IDS:
        label = inverter.split(".")[1].removesuffix("bar")
        bags += [(f"INV-{label} {s}", f"{inverter}.r{s}") for s in ("a", "b")]
    bags += [(f"RF-{pid.split('.')[1]}", pid) for pid in pack.RF_IDS]
    return bags


def write_bags(selection: Selection, path: Path | None = None) -> None:
    """Record the selection's bags; refuses to replace a bags file (they are physical)."""
    path = path or BAGS_FILE
    if path.exists():
        raise PackError(f"{path.name} exists; the bags are already fixed")
    doc = {
        "about": "10k pack parts by tape bag (roadmap 4.3); a re-measure updates a value, "
        "never a bag (owner, 2026-12-17)",
        "bags": [[a.bag, a.reading.number] for a in selection.assignments],
    }
    path.write_text(json.dumps(doc, indent=2) + "\n")


def read_bags(path: Path | None = None) -> list[tuple[str, int]] | None:
    """The fixed bags as (label, part number), or None if none are recorded."""
    path = path or BAGS_FILE
    if not path.exists():
        return None
    raw = json.loads(path.read_text())["bags"]
    bags = [(str(label), int(number)) for label, number in raw]
    if [label for label, _ in bags] != [label for label, _ in layout()]:
        raise PackError(f"{path.name}: bag labels do not match the pack layout")
    numbers = [n for _, n in bags]
    if len(set(numbers)) != len(numbers):
        raise PackError(f"{path.name}: a part is in two bags")
    return bags


def fixed(readings: Mapping[int, Reading], bags: list[tuple[str, int]]) -> Selection:
    """The recorded bags with each part's latest reading, held to the same checks (Q7)."""
    missing = sorted(pack.PART_NUMBERS - readings.keys())
    if missing:
        raise PackError("missing part readings: " + ", ".join(f"#{n}" for n in missing))
    in_range = [readings[n] for n in sorted(pack.PART_NUMBERS)]
    excluded = tuple(r for r in in_range if not pack.MIN_RATIO <= r.ratio <= pack.MAX_RATIO)
    bad = sorted({n for _, n in bags} & {r.number for r in excluded})
    if bad:
        raise PackError("bagged parts now out of range: " + ", ".join(f"#{n}" for n in bad))
    assignments = tuple(
        Assignment(label, readings[number], pid)
        for (label, number), (_, pid) in zip(bags, layout(), strict=True)
    )
    pairs = [(assignments[i].bag, assignments[i : i + 2]) for i in range(0, 18, 2)]
    worst_label, worst = max(
        pairs, key=lambda item: pack.pair_mismatch_percent(item[1][0].reading, item[1][1].reading)
    )
    largest = pack.pair_mismatch_percent(worst[0].reading, worst[1].reading)
    if largest > pack.MAX_PAIR_MISMATCH_PERCENT:
        raise PackError(
            f"largest pair mismatch {largest:.5f}% ({worst_label} #{worst[0].reading.number}/"
            f"#{worst[1].reading.number}) exceeds {pack.MAX_PAIR_MISMATCH_PERCENT:.2f}%"
        )
    all_median = float(median(r.ratio for r in in_range))
    return Selection(assignments, excluded, all_median, largest)


def selection_for(readings: Mapping[int, Reading], path: Path | None = None) -> Selection:
    """The fixed bags if recorded, else a fresh selection (`make results` uses this)."""
    bags = read_bags(path or BAGS_FILE)
    return pack.select(readings) if bags is None else fixed(readings, bags)


def _check_ids(rows: list[placement.Row], assigned: Mapping[str, Reading]) -> None:
    if len(assigned) != 23:
        raise PackError("selection must assign exactly 23 position IDs")
    ids = [row.position_id for row in rows]
    if len(set(ids)) != len(ids):
        raise PackError("placement.csv has duplicate position IDs")
    missing = sorted(assigned.keys() - set(ids))
    if missing:
        raise PackError("placement.csv lacks assigned IDs: " + ", ".join(missing))


def _with(row: placement.Row, reading: Reading) -> placement.Row:
    return replace(
        row,
        measured_ohms=f"{reading.ratio * pack.GOLD_NOMINAL_OHMS:.6f}",
        measured_run=f"{reading.run}#take{reading.take}",
    )


def _assigned(selection: Selection) -> dict[str, Reading]:
    return {a.position_id: a.reading for a in selection.assignments if a.position_id is not None}


def filled_placement(rows: list[placement.Row], selection: Selection) -> list[placement.Row]:
    """Fill only empty fixed-part cells; preserve every other placement row (DR-13)."""
    assigned = _assigned(selection)
    _check_ids(rows, assigned)
    for row in rows:
        if row.position_id not in assigned:
            continue
        if row.source != placement.SORTED_PACK or row.measured_ohms or row.measured_run or row.rows:
            raise PackError(
                f"{row.position_id}: placement row is filled or is not a sorted-pack part"
            )
    return [_with(r, assigned[r.position_id]) if r.position_id in assigned else r for r in rows]


def updated_placement(
    rows: list[placement.Row], selection: Selection, parts_by_take: Mapping[str, int]
) -> tuple[list[placement.Row], list[str]]:
    """Rewrite rows `pack select` filled whose part has a later reading; nothing else.

    Each assigned row must already hold a Pack reading of the same part as its bag, so
    a re-measure can change a value but never which part sits in a position.
    """
    assigned = _assigned(selection)
    _check_ids(rows, assigned)
    changed: list[str] = []
    result: list[placement.Row] = []
    for row in rows:
        reading = assigned.get(row.position_id)
        if reading is None:
            result.append(row)
            continue
        if row.source != placement.SORTED_PACK or not row.measured_run.startswith(PACK_RUN_PREFIX):
            raise PackError(f"{row.position_id}: not a row filled by pack select")
        held = parts_by_take.get(row.measured_run)
        if held != reading.number:
            raise PackError(
                f"{row.position_id}: holds part #{held} ({row.measured_run}), "
                f"its bag holds #{reading.number}"
            )
        if row.measured_run == f"{reading.run}#take{reading.take}":
            result.append(row)
            continue
        changed.append(row.position_id)
        result.append(_with(row, reading))
    return result, changed
