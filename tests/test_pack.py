"""Pack selection from fake JIG captures and pure selection cases (Q7, DR-21)."""

import csv
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from kiris import capture, paths, placement, results
from kiris.experiments import pack, pack_bags
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument, open_instrument

NOTES = (
    "10k pack #{start:02d}-#{stop:02d}; take k = part #(NN-1+k); "
    "jig h10/h15; DR-21 by the leads, 3 min wait"
)
DATE = datetime.fromisoformat("2026-12-13T12:00:00-05:00")


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


@pytest.fixture(autouse=True)
def no_fixed_bags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """These cases select afresh; the repo's recorded bags belong to the real pack."""
    monkeypatch.setattr(pack_bags, "BAGS_FILE", tmp_path / "no_bags.json")


def readings(ratios: list[float]) -> dict[int, pack.Reading]:
    """One synthetic reading per part for pure selection checks."""
    return {
        n: pack.Reading(n, ratio, "Pack_2026-12-13T12-00", n, DATE, 1)
        for n, ratio in enumerate(ratios, start=1)
    }


def paired_ratios() -> list[float]:
    """Twenty exact pairs, ordered from 0.980 to 1.018."""
    return [0.98 + (n // 2) * 0.002 for n in range(40)]


def fake_run(
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    start: int,
    ratios: list[float],
    notes: str | None = None,
    rounds: int = 20,
) -> Path:
    """Capture varying fake resistor values as consecutive JIG takes."""
    bench = FakeBench(noise_counts=0, r_gold=10_000, r_test=ratios[0] * 10_000)
    instrument = open_instrument(None, bench)
    assert isinstance(instrument, FakeInstrument)
    monkeypatch.setattr(capture, "open_instrument", lambda _port: instrument)

    def next_part(number: int) -> None:
        instrument.firmware.bench = replace(
            instrument.firmware.bench, r_test=ratios[number - 1] * 10_000
        )

    before = set(folder.iterdir()) if folder.exists() else set()
    arguments = [
        "jig",
        str(rounds),
        "--takes",
        str(len(ratios)),
        "--code",
        "2500",
        "--experiment",
        "Pack",
        "--notes",
        notes or NOTES.format(start=start, stop=start + len(ratios) - 1),
        "--out",
        str(folder),
    ]
    assert capture.main(arguments, pause=next_part) == 0
    (created,) = set(folder.iterdir()) - before
    return created


def test_selection_order_exclusions_and_median() -> None:
    ratios = paired_ratios()
    ratios[-1] = 1.025
    selected = pack.select(readings(ratios))
    assert [r.number for r in selected.excluded] == [40]
    assert [a.reading.number for a in selected.assignments[:2]] == [1, 2]
    assert [a.bag for a in selected.assignments[:2]] == ["DIV", "DIV"]
    assert [a.reading.number for a in selected.assignments[2:18]] == list(range(3, 19))
    assert [a.reading.number for a in selected.assignments[18:]] == list(range(19, 26))
    assert len({a.reading.number for a in selected.assignments}) == 25
    assert selected.max_pair_mismatch_percent == 0
    assert [a.position_id for a in selected.assignments[2:6]] == [
        "L1.x1bar.ra",
        "L1.x1bar.rb",
        "L1.x2bar.ra",
        "L1.x2bar.rb",
    ]
    assert [a.position_id for a in selected.assignments[18:]] == list(pack.RF_IDS)


def test_best_pair_first_then_disjoint_pairs() -> None:
    ratios = paired_ratios()
    for index in range(3, 40, 2):
        ratios[index] += 0.0001
    selected = pack.select(readings(ratios))
    pairs = [selected.assignments[i : i + 2] for i in range(0, 18, 2)]
    mismatch = [pack.pair_mismatch_percent(pair[0].reading, pair[1].reading) for pair in pairs]
    assert mismatch == sorted(mismatch)
    assert [a.reading.number for a in pairs[0]] == [1, 2]
    assert len({a.reading.number for pair in pairs for a in pair}) == 18
    assert all(pair[0].reading.number < pair[1].reading.number for pair in pairs)


def test_thresholds_refuse_selection() -> None:
    with pytest.raises(pack.PackError, match="missing part readings"):
        pack.select(readings(paired_ratios()[:-1]))
    with pytest.raises(pack.PackError, match="only 24 usable"):
        pack.select(readings([1.03] * 16 + paired_ratios()[16:]))
    with pytest.raises(pack.PackError, match="largest pair mismatch"):
        pack.select(readings([0.98 + n * 0.001 for n in range(40)]))


def test_fake_capture_loads_redo_and_rejects_ambiguous_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = fake_run(tmp_path, monkeypatch, 1, [1.0])
    redo = fake_run(tmp_path, monkeypatch, 1, [1.01])
    # Complete the 40-part set, so the loader can resolve the duplicate.
    rest = [
        fake_run(tmp_path, monkeypatch, start, [1.0] * min(10, 41 - start))
        for start in (2, 12, 22, 32)
    ]
    loaded = pack.load_readings([redo, *rest, first])
    assert loaded[1].run == redo.name
    assert loaded[1].ratio == pytest.approx(1.01, abs=0.0002)
    with pytest.raises(pack.PackError, match="duplicate without a later redo"):
        pack.load_readings([first, first, *rest])


def test_fake_capture_cli_writes_results_then_refuses_filled_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ratios = paired_ratios()
    for start in (1, 11, 21, 31):
        fake_run(tmp_path / "raw", monkeypatch, start, ratios[start - 1 : start + 9])
    placement_path = tmp_path / "placement.csv"
    # Start from the live placement with the sorted-pack cells blank, as before the sort.
    blank = [
        replace(row, measured_ohms="", measured_run="")
        if row.source == placement.SORTED_PACK
        else row
        for row in placement.read(paths.PLACEMENT_CSV)
    ]
    original = placement.to_text(blank)
    placement_path.write_text(original)
    out = tmp_path / "results"
    args = [
        "select",
        "--raw-dir",
        str(tmp_path / "raw"),
        "--out-dir",
        str(out),
        "--placement",
        str(placement_path),
        "--write-placement",
    ]
    assert pack.main(args) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["parts_measured"] == 40
    assert summary["max_pair_mismatch_percent"] <= 0.05
    with (out / "bags.csv").open(newline="") as stream:
        bags = list(csv.DictReader(stream))
    assert len(bags) == 25
    assert [b["bag"] for b in bags[:2]] == ["DIV", "DIV"]
    old_rows = placement.from_text(original)
    new_rows = placement.read(placement_path)
    changed = [(old, new) for old, new in zip(old_rows, new_rows, strict=True) if old != new]
    assert len(changed) == 23
    assert all(
        new.position_id in {a["position_id"] for a in summary["assignments"]} for _, new in changed
    )
    assert all(
        new.measured_run.startswith("Pack_") and "#take" in new.measured_run for _, new in changed
    )
    assert all(float(new.measured_ohms) > 0 for _, new in changed)
    assert all(
        old.rows == new.rows and old.nominal_ohms == new.nominal_ohms for old, new in changed
    )
    written = placement_path.read_bytes()
    assert pack.main(args) == 1
    assert placement_path.read_bytes() == written


def test_bad_notes_and_short_take_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = fake_run(tmp_path, monkeypatch, 1, [1.0], notes="10k pack #01-#01")
    with pytest.raises(pack.PackError, match="notes need"):
        pack.load_readings([bad])
    short = fake_run(tmp_path, monkeypatch, 2, [1.0], rounds=19)
    with pytest.raises(pack.PackError, match="at least 20 rounds"):
        pack.load_readings([short])


def test_cli_refuses_protected_output_dirs(tmp_path: Path) -> None:
    """Configurable output paths cannot put generated files into raw or calibration data."""
    assert pack.main(["select", "--raw-dir", str(tmp_path), "--out-dir", str(paths.RAW_DIR)]) == 1
    assert (
        pack.main(["select", "--raw-dir", str(tmp_path), "--out-dir", str(paths.CALIBRATION_DIR)])
        == 1
    )


@pytest.mark.parametrize("mapping", ["#k", "#(10+k)", "#(NN-1+k)"])
def test_take_mapping_forms_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapping: str
) -> None:
    start = 1 if mapping == "#k" else 11
    notes = (
        f"10k pack #{start:02d}-#{start + 1:02d}; take k = part {mapping}; "
        "jig h10/h15; DR-21: by the leads, 3 min wait"
    )
    run = fake_run(tmp_path, monkeypatch, start, [1.0, 1.01], notes=notes)
    with pytest.raises(pack.PackError, match="missing part readings"):
        pack.load_readings([run])  # the notes parse; only the other 38 parts are missing


def test_take_mapping_offset_must_match_the_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = "10k pack #11-#12; take k = part #(20+k); jig h10/h15; by the leads, 3 min wait"
    run = fake_run(tmp_path, monkeypatch, 11, [1.0, 1.01], notes=notes)
    with pytest.raises(pack.PackError, match=r"#\(20\+k\) does not start at part #11"):
        pack.load_readings([run])


def test_remeasure_flags_reach_chosen_parts_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ratios = paired_ratios()
    folders = [
        fake_run(tmp_path / "raw", monkeypatch, start, ratios[start - 1 : start + 9])
        for start in (1, 11, 21, 31)
    ]
    flags_file = tmp_path / "remeasure.json"
    flags_file.write_text(json.dumps({folders[0].name: {"takes": [1, 3], "reason": "charger"}}))
    flags = pack.load_remeasure(flags_file)
    assert flags == {folders[0].name: {1: "charger", 3: "charger"}}
    loaded = pack.load_readings(folders, flags)
    assert [n for n, r in loaded.items() if r.remeasure] == [1, 3]
    assert all(r.round_sd_percent >= 0 for r in loaded.values())
    out = tmp_path / "results"
    args = ["select", "--raw-dir", str(tmp_path / "raw"), "--out-dir", str(out)]
    assert pack.main([*args, "--remeasure", str(flags_file)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    chosen = {a["part_number"] for a in summary["assignments"]}
    expected = sorted(chosen & {1, 3})
    assert expected  # the paired ratios put at least one flagged part in a bag
    assert sorted(f["part_number"] for f in summary["remeasure"]) == expected
    with (out / "bags.csv").open(newline="") as stream:
        flagged = [int(b["part_number"]) for b in csv.DictReader(stream) if b["remeasure"]]
    assert sorted(flagged) == expected
    assert pack.load_remeasure(tmp_path / "absent.json") == {}


def test_make_results_regenerates_the_pack_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    ratios = paired_ratios()
    for start in (1, 11, 21, 31):
        fake_run(raw, monkeypatch, start, ratios[start - 1 : start + 9])
    out = tmp_path / "results"
    assert results.main(raw=raw, out=out) == 0
    summary = json.loads((out / "pack" / "summary.json").read_text())
    assert summary["parts_measured"] == 40
    assert len(summary["assignments"]) == 25
    # An incomplete pack (one run missing) is a failure, not a silent skip.
    for run in sorted(raw.glob("Pack_*"))[:1]:
        for file in run.iterdir():
            file.unlink()
        run.rmdir()
    assert results.main(raw=raw, out=out) == 1
