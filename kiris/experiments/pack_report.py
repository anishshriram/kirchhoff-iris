"""Write reproducible pack bag and summary files (Q7, DR-13, DR-21)."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kiris.experiments.pack import Assignment, Selection

GOLD_NOMINAL_OHMS = 10_000.0  # C2: the model uses ratios; this is the GOLD nominal value
BAG_COLUMNS = ("bag", "part_number", "ratio", "ohms", "run", "take", "remeasure")


def _bag_text(selection: Selection) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=BAG_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for assignment in selection.assignments:
        reading = assignment.reading
        writer.writerow(
            {
                "bag": assignment.bag,
                "part_number": reading.number,
                "ratio": f"{reading.ratio:.9f}",
                "ohms": f"{reading.ratio * GOLD_NOMINAL_OHMS:.6f}",
                "run": reading.run,
                "take": reading.take,
                "remeasure": reading.remeasure or "",
            }
        )
    return buffer.getvalue()


def _summary_text(selection: Selection) -> str:
    def record(assignment: Assignment) -> dict[str, object]:
        reading = assignment.reading
        return {
            "bag": assignment.bag,
            "part_number": reading.number,
            "position_id": assignment.position_id,
            "ratio": reading.ratio,
            "ohms": reading.ratio * GOLD_NOMINAL_OHMS,
            "run": reading.run,
            "take": reading.take,
            "round_sd_percent": reading.round_sd_percent,
            "remeasure": reading.remeasure,
        }

    summary = {
        "parts_measured": 40,
        "parts_usable": 40 - len(selection.excluded),
        "median_ratio_all_40": selection.median_ratio,
        "excluded": [
            {"part_number": r.number, "ratio": r.ratio, "run": r.run, "take": r.take}
            for r in selection.excluded
        ],
        "max_pair_mismatch_percent": selection.max_pair_mismatch_percent,
        "remeasure": [
            {"bag": a.bag, "part_number": a.reading.number, "reason": a.reading.remeasure}
            for a in selection.assignments
            if a.reading.remeasure is not None
        ],
        "assignments": [record(a) for a in selection.assignments],
    }
    return json.dumps(summary, indent=2) + "\n"


def atomic_write(path: Path, content: str) -> None:
    """Replace a generated file atomically, so a stopped run cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_results(selection: Selection, out_dir: Path) -> None:
    """Write the selected bags and evidence summary to results/pack."""
    atomic_write(out_dir / "summary.json", _summary_text(selection))
    atomic_write(out_dir / "bags.csv", _bag_text(selection))
