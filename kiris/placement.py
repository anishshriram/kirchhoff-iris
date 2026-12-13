"""`data/build/placement.csv`: the build checklist, one row per resistor position (Q12, DR-13).

Generated from `weights.json` by the picker (Q12, Q15: nothing copied by hand).
Columns: the position ID and where it goes, the target and nominal part, and the
measured value with the jig run that measured it. `rows` (breadboard rows) is
filled in by the board map (roadmap 6.1). Measured values are written by later
steps (the 10k sort, roadmap 4.3; part measurements, 6.7) and are never
overwritten by a fresh pick (AGENTS.md stop-and-ask 6).
"""

import csv
import io
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from kiris import positions as pos
from kiris.picker import PACK, Part, error

SORTED_PACK = f"{PACK} (10k sort)"  # Rf and inverter resistors come from the sorted 40


@dataclass(frozen=True)
class Row:
    """One line of placement.csv, as text."""

    position_id: str
    board: str
    opamp: str
    role: str
    line: str
    target_ohms: str
    parts: str
    source: str
    nominal_ohms: str
    nominal_error_pct: str
    measured_ohms: str = ""
    measured_run: str = ""
    rows: str = ""


COLUMNS = tuple(f.name for f in fields(Row))


class PlacementError(ValueError):
    """placement.csv is malformed, or writing it would lose measured values."""


def rows_for(positions: Iterable[pos.Position], picked: Mapping[str, Part]) -> list[Row]:
    """A row for every position: picked kit parts for weights and biases, sorted pack 10k
    for Rf and the inverter resistors (Q7)."""
    out: list[Row] = []
    for p in positions:
        part = picked.get(p.id)
        if part is None:
            if p.role in (pos.Role.WEIGHT, pos.Role.BIAS):
                raise PlacementError(f"{p.id}: no part picked")
            parts, source, nominal = "10k", SORTED_PACK, p.ideal_ohms
            err = 0.0
        else:
            parts, source, nominal = part.label, part.sources, part.ohms
            err = error(part, p.ideal_ohms)
        out.append(
            Row(
                position_id=p.id,
                board=p.board,
                opamp=p.opamp,
                role=p.role.value,
                line=p.line if p.role in (pos.Role.WEIGHT, pos.Role.BIAS) else p.source,
                target_ohms=f"{p.ideal_ohms:.1f}",
                parts=parts,
                source=source,
                nominal_ohms=f"{nominal:.1f}",
                nominal_error_pct=f"{err * 100:+.3f}",
            )
        )
    return out


def to_text(rows: Iterable[Row]) -> str:
    """CSV text with a header."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    return buffer.getvalue()


def from_text(text: str) -> list[Row]:
    """Rows from CSV text; PlacementError if the columns are wrong."""
    reader = csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise PlacementError(f"placement.csv columns must be {list(COLUMNS)}")
    return [Row(**record) for record in reader]


def read(path: Path) -> list[Row]:
    """placement.csv, checked."""
    return from_text(path.read_text())


def measured(rows: Iterable[Row]) -> list[str]:
    """Position IDs that already carry a measured value or a board row."""
    return [r.position_id for r in rows if r.measured_ohms or r.measured_run or r.rows]


def write(rows: list[Row], path: Path) -> None:
    """Write placement.csv; refuse if the existing file holds measured values or rows."""
    if path.is_file():
        kept = measured(read(path))
        if kept:
            raise PlacementError(
                f"{path} already has measured values or rows for {', '.join(kept)}; "
                "a fresh pick would lose them (stop and ask)"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_text(rows))


def nominal_ohms(rows: Iterable[Row]) -> dict[str, float]:
    """Nominal resistance by position ID (model level M2, Q14)."""
    return {r.position_id: float(r.nominal_ohms) for r in rows}
