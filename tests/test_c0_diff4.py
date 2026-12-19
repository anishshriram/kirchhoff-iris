"""C0 in the DR-29 layout: differential channels onto ADS #3 A0-A3, refs onto A3."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from test_c0 import SMALL, write

from kiris import calibration, channels
from kiris.convert import LSB_VOLTS, network_units, ref_volts
from kiris.experiments import c0, c0_analysis, c0_compare, c0_layout, c0_report
from kiris.fake_firmware import FakeBench

DIFF4 = channels.DIFF4
QUIET = FakeBench(wiring="c0", adc="diff4", noise_counts=0.3)
GROUNDS = (1.5e-3, -2.7e-3, 0.0, 4.0e-3)  # volts, ADS #1-#4
DIFFERENTIAL = [k for k, s in enumerate(DIFF4.slot) if s < 3]
REFS = [DIFF4.index(r) for r in channels.REF_NAMES]


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


@pytest.fixture(autouse=True)
def no_live_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(c0_report, "pinned_for", lambda folder: None)


def gains(**by_name: float) -> tuple[float, ...]:
    return tuple(by_name.get(n, 1.0) for n in DIFF4.names)


def analysed(bench: FakeBench, root: Path) -> c0_analysis.C0Result:
    return c0_analysis.analyse(*c0_analysis.load(write(bench, SMALL, root)))


def test_geometry() -> None:
    geo = c0_layout.geometry(DIFF4)
    y1, ref3 = DIFF4.index("y1"), DIFF4.index("ref_3")
    assert [geo.anchor[k] for k in DIFFERENTIAL] == [y1] * 12
    assert [geo.anchor[k] for k in REFS] == [ref3] * 4
    assert [DIFF4.names[k] for k in REFS if geo.offset_only[k]] == list(channels.REF_NAMES)
    assert [[DIFF4.names[k] for k in c] for c in geo.chips] == [
        ["x1", "x2", "x3"],
        ["h1", "h2", "h3"],
        ["y1", "y2", "y3"],
        ["x4", "h4", "spare"],
    ]
    assert geo.stability_names == [DIFF4.names[k] for c in geo.chips for k in c]
    assert c0_layout.SE3.stability_names == ["ADS #1", "ADS #2", "ADS #3"]


def test_run_file_and_plan(tmp_path: Path) -> None:
    folder = write(QUIET, SMALL, tmp_path)
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["adc"]["mode"] == "diff4"
    assert json.loads((folder / "plan.json").read_text())["harness"] == c0.HARNESS["diff4"]
    meas, _jig, plan = c0_analysis.load(folder)
    assert meas.layout is DIFF4 and plan == SMALL


def test_fit_recovers_gains_and_offsets_and_ignores_chip_grounds(tmp_path: Path) -> None:
    g = gains(x1=1.001, h2=0.999, x4=1.0006, spare=0.9995, y3=1.0004)
    offsets = tuple(8.0 if n == "h4" else -4.0 if n == "x2" else 0.0 for n in DIFF4.names)
    bench = dataclasses.replace(QUIET, adc_gain=g, adc_offset_counts=offsets)
    flat = analysed(bench, tmp_path / "flat")
    grounded = analysed(dataclasses.replace(bench, chip_ground_volts=GROUNDS), tmp_path / "g")
    for result in (flat, grounded):
        assert result.adc == "diff4" and result.channels == list(DIFF4.names)
        assert np.allclose(
            np.array(result.gain)[DIFFERENTIAL], 1 / np.array(g)[DIFFERENTIAL], atol=3e-5
        )
        diff_offsets = np.array(result.offset_volts)[DIFFERENTIAL] * 1e3
        assert np.allclose(diff_offsets, -np.array(offsets)[DIFFERENTIAL] * 0.125, atol=0.06)
        assert result.passed and result.chip_rule.rule == "roadmap"
    # Chip grounds cancel in the differential channels and land in the refs' offsets.
    k = DIFFERENTIAL
    assert np.allclose(
        np.array(flat.offset_volts)[k], np.array(grounded.offset_volts)[k], atol=1e-5
    )
    ref_offsets = np.array(grounded.offset_volts)[REFS]
    assert np.allclose(ref_offsets, np.array(GROUNDS) - GROUNDS[2], atol=5e-5)
    assert all(grounded.gain[r] == 1.0 for r in REFS)
    assert len(grounded.stability_gain) == 12


def test_calibration_file_round_trip_and_conversion(tmp_path: Path) -> None:
    g = gains(h1=1.002, h3=0.998, x4=1.001)
    bench = dataclasses.replace(QUIET, adc_gain=g, chip_ground_volts=GROUNDS)
    result = analysed(bench, tmp_path)
    doc = c0_analysis.calibration_doc(result, "abc1234", "2026-12-18T17:00:00-05:00")
    assert doc["format"] == 2 and doc["adc_mode"] == "diff4"
    assert doc["criteria"]["residual_limit_channels"] == [DIFF4.names[k] for k in DIFFERENTIAL]
    assert calibration.validate(doc) == []
    path = calibration.save(doc, tmp_path / "cal")
    cal = calibration.load_c0(path)
    assert cal.adc == "diff4"
    # One harness level read by every channel: calibrated, all agree with y1 - ref.
    raw = np.array([[round(0.7 / LSB_VOLTS * gk) for gk in g]])
    raw[0, REFS] = np.round((2.48 - np.array(GROUNDS)) / LSB_VOLTS)
    nodes = network_units(raw, DIFF4, cal)
    assert np.allclose(nodes, 0.7, atol=2e-4)
    assert np.allclose(ref_volts(raw, DIFF4, cal), 2.48 - GROUNDS[2], atol=2e-4)


def test_old_and_new_files_validate() -> None:
    se3 = {
        "kind": "C0",
        "run_id": "C0_2026-12-11T22-25",
        "channels": list(channels.SE3.names),
        "gain": [1.0] * 12,
        "offset_volts": [0.0] * 12,
        "passed": True,
    }
    assert calibration.validate(se3) == []  # format 1: no format, no adc_mode
    assert calibration.to_calibration(se3).adc == "se3"
    diff4 = {**se3, "format": 2, "adc_mode": "diff4", "channels": list(DIFF4.names)}
    assert calibration.validate(diff4) != []  # 12 values for 16 channels
    diff4 |= {"gain": [1.0] * 16, "offset_volts": [0.0] * 16}
    assert calibration.validate(diff4) == []
    assert calibration.validate({**diff4, "format": 1}) != []
    assert calibration.validate({**diff4, "channels": list(channels.SE3.names)}) != []


def test_ref_residuals_are_reported_not_gated(tmp_path: Path) -> None:
    meas, jig, plan = c0_analysis.load(write(QUIET, SMALL, tmp_path))
    base = c0_analysis.analyse(meas, jig, plan)
    ref1, h2 = DIFF4.index("ref_1"), DIFF4.index("h2")
    for column, fails in ((ref1, False), (h2, True)):
        takes = list(meas.takes)
        for i in range(1, plan.hold_take - 1, 2):
            bumped = takes[i].copy()
            bumped[:, column] += 8 * (i % 4)  # up to 3 mV of wander between points
            takes[i] = bumped
        result = c0_analysis.analyse(dataclasses.replace(meas, takes=tuple(takes)), jig, plan)
        assert result.max_residual_mv[column] > c0_analysis.RESIDUAL_LIMIT_MV
        assert result.passed is not fails and base.passed
        assert result.residual_pass[column] is not fails
        if not fails:
            assert "ref_1" in c0_report.report(result)
            assert "reported only" in c0_report.report(result)


ADS1_HIGH = gains(x1=1.003, x2=1.003, x3=1.003)


def with_gain(base: tuple[float, ...], value: float, *names: str) -> tuple[float, ...]:
    return tuple(value if n in names else g for n, g in zip(DIFF4.names, base, strict=True))


def two_runs(root: Path, second: tuple[float, ...] = ADS1_HIGH) -> Path:
    write(dataclasses.replace(QUIET, adc_gain=ADS1_HIGH), SMALL, root, fake=False)
    return write(dataclasses.replace(QUIET, adc_gain=second, seed=1), SMALL, root, fake=False)


def test_dr17_with_four_chips_channel_by_channel(tmp_path: Path) -> None:
    second = two_runs(tmp_path / "stable")
    result = c0_report.run(second, tmp_path / "results")
    assert not result.chip_pass and result.chip_rule.rule == "DR-17" and result.passed
    assert result.chip_rule.change_pct is not None and len(result.chip_rule.change_pct) == 12
    assert "h1 " in c0_report.report(result)
    # One channel moving 0.03% fails rule 3 even though its chip mean moves 0.01%.
    moved_run = two_runs(tmp_path / "moved", with_gain(ADS1_HIGH, 1.0003, "h2"))
    moved = c0_report.run(moved_run, tmp_path / "r2")
    assert moved.chip_rule.rule is None and "moved" in moved.chip_rule.reason


def test_dr17_holds_ads2_to_ads4_to_the_limit(tmp_path: Path) -> None:
    off = with_gain(ADS1_HIGH, 1.002, "x4", "h4", "spare")
    write(dataclasses.replace(QUIET, adc_gain=off), SMALL, tmp_path, fake=False)
    second = write(dataclasses.replace(QUIET, adc_gain=off, seed=1), SMALL, tmp_path, fake=False)
    result = c0_report.run(second, tmp_path / "results")
    assert result.chip_rule.rule is None
    assert "ADS #2, #3 and #4" in result.chip_rule.reason


def test_previous_run_and_pin_must_share_the_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    se3_bench = FakeBench(wiring="c0", noise_counts=0.3)
    old = write(se3_bench, SMALL, tmp_path, fake=False)
    new = write(QUIET, SMALL, tmp_path, fake=False)
    assert c0_report.reference_for(new) is None  # the se3 run before it doesn't count
    newer = write(dataclasses.replace(QUIET, seed=2), SMALL, tmp_path, fake=False)
    reference = c0_report.reference_for(newer)
    assert reference is not None and reference[0] == new.name and len(reference[1]) == 12
    # A pin of the other layout is not held against the run (DR-29).
    cal_dir = tmp_path / "cal"
    se3_doc = c0_analysis.calibration_doc(
        c0_analysis.analyse(*c0_analysis.load(old)), "abc1234", "2026-12-18T17:00:00-05:00"
    )
    pin = calibration.save(se3_doc, cal_dir)
    monkeypatch.undo()
    monkeypatch.setenv("KIRIS_PORT", "")
    from kiris.experiments import bench_model

    monkeypatch.setattr(bench_model, "pin_for_run", lambda run_id, before=False: pin)
    assert c0_report.pinned_for(new) is None
    assert c0_report.pinned_for(old) is not None


def test_compare_within_a_layout_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = write(QUIET, SMALL, tmp_path)
    b = write(dataclasses.replace(QUIET, adc_gain=gains(h2=1.001), seed=3), SMALL, tmp_path)
    result = c0_compare.compare(c0_compare.source(b), c0_compare.source(a))
    assert result.adc == "diff4" and result.anchors == ["y1", "ref_3"]
    assert result.moved == ["h2"] and len(result.chip_gain_new) == 4
    assert "ref_1" in c0_compare.report(result)
    se3 = write(FakeBench(wiring="c0", noise_counts=0.3), SMALL, tmp_path)
    with pytest.raises(ValueError, match="DR-29"):
        c0_compare.compare(c0_compare.source(b), c0_compare.source(se3))
    assert c0.main(["compare", str(b), "--against", str(se3), "--out", str(tmp_path / "r")]) == 1
    assert "one ADC layout" in capsys.readouterr().err


def test_ref_residual_over_1_mv_is_flagged_not_failed(tmp_path: Path) -> None:
    """Owner, 2026-12-18: ref residuals stay reported-only, with a warning over 1 mV."""
    meas, jig, plan = c0_analysis.load(write(QUIET, SMALL, tmp_path))
    ref2 = DIFF4.index("ref_2")
    for step, flagged in ((3, False), (12, True)):  # 0.375 mV or 1.5 mV per step
        takes = list(meas.takes)
        for i in range(1, plan.hold_take - 1, 2):
            bumped = takes[i].copy()
            bumped[:, ref2] += step * (i % 4)
            takes[i] = bumped
        result = c0_analysis.analyse(dataclasses.replace(meas, takes=tuple(takes)), jig, plan)
        assert result.passed and result.residual_pass[ref2]
        assert any(w.startswith("ref_2: residual") for w in result.warnings) is flagged
