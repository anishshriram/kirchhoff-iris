"""Fixed pack bags, re-measure notes and placement updates (owner, 2026-12-17; Q7, DR-21)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_pack import NOTES, fake_run, paired_ratios

from kiris import paths, placement, results
from kiris.experiments import pack, pack_bags

DIV_NOTE = "jig h10/h15; DR-21: by the leads, 3 min wait"


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")
    monkeypatch.setattr(pack_bags, "BAGS_FILE", tmp_path / "pack_bags.json")


def sort_runs(raw: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    ratios = paired_ratios()
    return [
        fake_run(raw, monkeypatch, start, ratios[start - 1 : start + 9])
        for start in (1, 11, 21, 31)
    ]


def blank_placement(path: Path) -> Path:
    rows = [
        replace(row, measured_ohms="", measured_run="")
        if row.source == placement.SORTED_PACK
        else row
        for row in placement.read(paths.PLACEMENT_CSV)
    ]
    path.write_text(placement.to_text(rows))
    return path


def remeasure(raw: Path, monkeypatch: pytest.MonkeyPatch, parts: dict[int, float]) -> Path:
    mapping = ", ".join(f"take {k} = #{n}" for k, n in enumerate(parts, start=1))
    notes = f"re-measure: {mapping}; {DIV_NOTE}"
    return fake_run(raw, monkeypatch, 1, list(parts.values()), notes=notes)


def test_remeasure_notes_name_each_take() -> None:
    notes = f"re-measure: take 1 = #25, take 2 = #29, take 3 = #30; {DIV_NOTE}"
    assert list(pack._note_range(notes, "r")) == [25, 29, 30]
    for bad in ("take 2 = #25", "take 1 = #25, take 2 = #25", "take 1 = #41"):
        with pytest.raises(pack.PackError, match="re-measure"):
            pack._note_range(f"re-measure: {bad}; {DIV_NOTE}", "r")
    with pytest.raises(pack.PackError, match="by the leads"):
        pack._note_range("re-measure: take 1 = #25; jig h10/h15", "r")


def test_stopped_runs_are_skipped_with_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped = fake_run(tmp_path, monkeypatch, 1, [1.0], notes=NOTES.format(start=1, stop=1))
    meta = json.loads((stopped / "metadata.json").read_text())
    meta["notes"] += " [stopped at take 2: interrupted by the operator]"
    (stopped / "metadata.json").write_text(json.dumps(meta))
    complete, skipped = pack.complete_folders([stopped])
    assert complete == [] and skipped and "stopped early" in skipped[0]


def test_fixed_bags_keep_parts_and_take_the_latest_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    first = pack.select(pack.load_readings(sort_runs(raw, monkeypatch)))
    pack_bags.write_bags(first)
    with pytest.raises(pack.PackError, match="already fixed"):
        pack_bags.write_bags(first)
    bags = pack_bags.read_bags()
    assert bags == [(a.bag, a.reading.number) for a in first.assignments]
    moved = first.assignments[2].reading.number  # an inverter part
    redo = remeasure(raw, monkeypatch, {moved: first.assignments[2].reading.ratio + 0.0002})
    readings = pack.load_readings(sorted(raw.iterdir()))
    kept = pack_bags.fixed(readings, bags)
    assert [(a.bag, a.reading.number) for a in kept.assignments] == bags
    assert kept.assignments[2].reading.run == redo.name
    far = {moved: first.assignments[2].reading.ratio + 0.01}
    remeasure(raw, monkeypatch, far)  # a later redo, now 1% off its partner
    with pytest.raises(pack.PackError, match="largest pair mismatch"):
        pack_bags.fixed(pack.load_readings(sorted(raw.iterdir())), bags)


def test_update_placement_rewrites_only_remeasured_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    sort_runs(raw, monkeypatch)
    path = blank_placement(tmp_path / "placement.csv")
    out = tmp_path / "out"
    base = ["select", "--raw-dir", str(raw), "--out-dir", str(out), "--placement", str(path)]
    assert pack.main([*base, "--write-placement", "--write-bags"]) == 0
    before = placement.read(path)
    bags = pack_bags.read_bags()
    assert bags is not None
    label, number = bags[2]
    old = next(r for r in before if r.position_id == "L1.x1bar.ra")
    redo = remeasure(raw, monkeypatch, {number: float(old.measured_ohms) / 10_000 + 0.0001})
    assert pack.main([*base, "--write-placement"]) == 1  # filled rows are never refilled
    assert pack.main([*base, "--update-placement"]) == 0
    after = placement.read(path)
    changed = [(o, n) for o, n in zip(before, after, strict=True) if o != n]
    assert [n.position_id for _, n in changed] == ["L1.x1bar.ra"]
    assert changed[0][1].measured_run == f"{redo.name}#take1"
    assert pack.main([*base, "--update-placement"]) == 0  # nothing newer: unchanged
    assert placement.read(path) == after
    summary = json.loads((out / "summary.json").read_text())
    assert [a["part_number"] for a in summary["assignments"]] == [n for _, n in bags]
    assert label == "INV-x1 a"


def test_update_placement_refuses_rows_it_did_not_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    folders = sort_runs(raw, monkeypatch)
    selection = pack.select(pack.load_readings(folders))
    rows = placement.read(blank_placement(tmp_path / "placement.csv"))
    with pytest.raises(pack.PackError, match="not a row filled by pack select"):
        pack_bags.updated_placement(rows, selection, pack.take_parts(folders))
    filled = pack_bags.filled_placement(rows, selection)
    wrong = {k: v + 1 for k, v in pack.take_parts(folders).items()}  # parts moved bags
    with pytest.raises(pack.PackError, match="its bag holds"):
        pack_bags.updated_placement(filled, selection, wrong)


def test_results_keep_the_fixed_bags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "raw"
    first = pack.select(pack.load_readings(sort_runs(raw, monkeypatch)))
    pack_bags.write_bags(first)
    part = first.assignments[0].reading.number
    remeasure(raw, monkeypatch, {part: first.assignments[0].reading.ratio - 0.0003})
    assert results.main(raw=raw, out=tmp_path / "results") == 0
    summary = json.loads((tmp_path / "results" / "pack" / "summary.json").read_text())
    assert [a["part_number"] for a in summary["assignments"]] == [
        a.reading.number for a in first.assignments
    ]
