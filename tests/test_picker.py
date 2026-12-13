"""Resistor picker (Q7, DR-23): part arithmetic, the choice rule, stock, and the M2 check."""

import json
from pathlib import Path

import numpy as np
import pytest

from kiris import data, paths, picker, picker_report, placement, weights_file
from kiris import positions as pos
from kiris.picker import (
    PAR_THEN_SERIES,
    PARALLEL,
    SERIES,
    SERIES_THEN_PAR,
    SINGLE,
    Part,
    allocate,
    candidates,
    pick,
)


def test_series_and_parallel_arithmetic() -> None:
    assert Part((10e3,), SINGLE).ohms == 10e3
    assert Part((47e3, 68e3), SERIES).ohms == pytest.approx(115e3)
    assert Part((10e3, 10e3), PARALLEL).ohms == pytest.approx(5e3)
    assert Part((10e3, 20e3, 20e3), PARALLEL).ohms == pytest.approx(5e3)
    assert Part((68e3, 68e3, 2.2e3), PAR_THEN_SERIES).ohms == pytest.approx(36.2e3)
    assert Part((10e3, 47e3, 100e3), SERIES_THEN_PAR).ohms == pytest.approx(57e3 * 100e3 / 157e3)


def test_labels_and_names() -> None:
    assert Part((2.2e3,), SINGLE).label == "2.2k"
    assert Part((47e3, 68e3), SERIES).label == "47k+68k"
    assert Part((680e3, 680e3), PARALLEL).label == "680k||680k"
    assert Part((68e3, 68e3, 2.2e3), PAR_THEN_SERIES).label == "(68k||68k)+2.2k"
    assert Part((10e3, 47e3, 100e3), SERIES_THEN_PAR).label == "(10k+47k)||100k"
    assert [picker.name(v) for v in (330, 1e6, 10e3)] == ["330", "1M", "10k"]
    assert Part((4.7e3, 10e3), SERIES).sources == "kit+pack"


def test_stock_list_has_330_not_300_ohm() -> None:
    assert 330 in picker.KIT_OHMS and 300 not in picker.KIT_OHMS
    assert 300e3 in picker.KIT_OHMS  # 300k is a separate kit value
    assert len(picker.KIT_OHMS) == 30


def test_default_stock_takes_10k_from_the_pack_less_the_reserved() -> None:
    stock = picker.default_stock()
    assert stock[10e3] == 97 - 25  # pack free less Rf, inverter pairs and divider
    assert all(n == 20 for v, n in stock.items() if v != 10e3)


def test_a_single_within_1pct_beats_a_closer_pair() -> None:
    stock = {10e3: 20, 1e6: 20, 22: 20}
    target = 10.08e3  # 10k is 0.79% off; 10k + 22 is 0.58% off
    assert pick(target, stock) == Part((10e3,), SINGLE)


def test_a_pair_within_1pct_beats_a_closer_triple() -> None:
    stock = {20e3: 20, 51e3: 20, 47e3: 20, 1e3: 20}
    target = 14.38e3  # 20k||51k = 14.366k (-0.10%); a triple may be closer
    best = pick(target, stock)
    assert len(best.values) == 2


def test_a_triple_when_no_pair_is_within_1pct() -> None:
    stock = {v: 20 for v in picker.KIT_OHMS if v >= 1e3}
    best = pick(36280, stock)  # L2.y1.bias: the best pair, 68k||68k, is -6.3% off
    assert len(best.values) == 3
    assert abs(picker.error(best, 36280)) < 0.002


def test_stock_runs_out_and_the_next_part_is_used() -> None:
    targets = {"a": 5e3, "b": 5e3}
    chosen = allocate(targets, {10e3: 2, 5.1e3: 20, 20e3: 20})
    assert sorted(p.label for p in chosen.values()) == ["10k||10k", "5.1k"]


def test_allocate_never_uses_more_than_the_stock() -> None:
    model = weights_file.load(paths.WEIGHTS_JSON)
    targets = {
        p.id: p.ideal_ohms
        for p in pos.build(model.network, model.masks)
        if p.role in (pos.Role.WEIGHT, pos.Role.BIAS)
    }
    stock = picker.default_stock()
    chosen = allocate(targets, stock)
    assert set(chosen) == set(targets)
    used = picker.stock_used(chosen.values())
    assert all(used[picker.name(v)] <= n for v, n in stock.items() if picker.name(v) in used)
    assert max(abs(picker.error(chosen[k], t)) for k, t in targets.items()) < 0.01


def test_candidates_without_triples() -> None:
    parts = candidates([1e3, 2e3], triples=False)
    assert {len(p.values) for p in parts} == {1, 2}
    assert len(parts) == 2 + 2 * 3


def test_m2_with_exact_parts_equals_m1() -> None:
    model = weights_file.load(paths.WEIGHTS_JSON)
    ideal = {p.id: p.ideal_ohms for p in pos.build(model.network, model.masks)}
    iris = data.load()
    x = data.scale(iris.features, model.scaling)
    check = picker_report.rounding_check(model, ideal, x, iris.labels)
    assert max(check.max_mv.values()) < 1e-9
    assert check.flips == [] and check.accuracy_m1 == check.accuracy_m2


def test_margins_are_top_minus_runner_up() -> None:
    y = np.array([[0.1, 0.5, -0.2], [1.0, 0.9, 0.0]])
    assert picker_report.margins(y) == pytest.approx([0.4, 0.1])


def test_command_writes_placement_and_results(tmp_path: Path) -> None:
    csv_path, results = tmp_path / "placement.csv", tmp_path / "results"
    code = picker_report.main(["--placement", str(csv_path), "--results", str(results)])
    assert code == 0
    rows = placement.read(csv_path)
    assert len(rows) == 52 and len({r.position_id for r in rows}) == 52
    summary = json.loads((results / "summary.json").read_text())
    assert summary["m2_vs_m1"]["flips"] == []
    # A second pick refuses once a measured value is in the file (stop-and-ask 6).
    first = rows[0]
    rows[0] = placement.Row(**{**first.__dict__, "measured_ohms": "9990.0"})
    csv_path.write_text(placement.to_text(rows))
    assert picker_report.main(["--placement", str(csv_path), "--results", str(results)]) == 1
    assert placement.read(csv_path)[0].measured_ohms == "9990.0"
