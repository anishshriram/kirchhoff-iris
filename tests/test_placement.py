"""placement.csv: one row per position, round trip, and measured values never overwritten."""

from pathlib import Path

import pytest

from kiris import paths, placement, weights_file
from kiris import positions as pos
from kiris.picker import SERIES, SINGLE, Part


def positions() -> tuple[pos.Position, ...]:
    model = weights_file.load(paths.WEIGHTS_JSON)
    return pos.build(model.network, model.masks)


def some_rows() -> list[placement.Row]:
    ps = positions()
    picked = {p.id: Part((10e3,), SINGLE) for p in ps if p.role in (pos.Role.WEIGHT, pos.Role.BIAS)}
    return placement.rows_for(ps, picked)


def test_every_position_once_with_sorted_pack_for_fixed_resistors() -> None:
    rows = some_rows()
    assert [r.position_id for r in rows] == [p.id for p in positions()]
    fixed = [r for r in rows if r.role in ("feedback", "input")]
    assert len(fixed) == 15 + 8
    assert all(r.source == placement.SORTED_PACK and r.parts == "10k" for r in fixed)
    assert all(r.measured_ohms == "" and r.rows == "" for r in rows)


def test_weight_rows_carry_part_and_error() -> None:
    ps = positions()
    weight = next(p for p in ps if p.role == pos.Role.WEIGHT)
    part = Part((47e3, 68e3), SERIES)
    rows = placement.rows_for(
        ps, {**{p.id: part for p in ps if p.role in (pos.Role.WEIGHT, pos.Role.BIAS)}}
    )
    row = next(r for r in rows if r.position_id == weight.id)
    assert row.parts == "47k+68k" and row.source == "kit+kit"
    assert float(row.nominal_error_pct) == pytest.approx(
        (115e3 / weight.ideal_ohms - 1) * 100, abs=1e-3
    )
    assert row.line == weight.line


def test_missing_pick_is_refused() -> None:
    with pytest.raises(placement.PlacementError):
        placement.rows_for(positions(), {})


def test_round_trip(tmp_path: Path) -> None:
    rows = some_rows()
    path = tmp_path / "placement.csv"
    placement.write(rows, path)
    assert placement.read(path) == rows


def test_measured_values_and_rows_are_never_overwritten(tmp_path: Path) -> None:
    rows = some_rows()
    path = tmp_path / "placement.csv"
    placement.write(rows, path)
    placement.write(rows, path)  # nothing measured yet: a fresh pick may replace it
    for field in ("measured_ohms", "measured_run", "rows"):
        changed = list(rows)
        changed[3] = placement.Row(**{**rows[3].__dict__, field: "x"})
        path.write_text(placement.to_text(changed))
        with pytest.raises(placement.PlacementError, match=rows[3].position_id):
            placement.write(rows, path)
        assert placement.read(path)[3] == changed[3]


def test_wrong_columns_are_refused() -> None:
    with pytest.raises(placement.PlacementError):
        placement.from_text("position_id,parts\nL1.h1.rf,10k\n")
