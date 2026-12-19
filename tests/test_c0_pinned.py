"""DR-17 amendment (owner, 2026-12-17): chip gains also within 0.02% of the pinned C0 file."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from test_c0 import ADS1_HIGH, QUIET, SMALL, two_runs, write

from kiris import calibration, paths
from kiris.experiments import c0, c0_analysis, c0_report
from kiris.experiments.bench_model import pinned_calibration
from kiris.experiments.c0_rule import STABILITY_LIMIT_PCT, chip_rule

CHIP = np.array([0.99713, 1.00032, 1.00020])  # ADS #1 high, as pinned (DR-17)


def shifted(pct: float) -> list[float]:
    return [float(g * (1 + pct / 100)) for g in CHIP]


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def test_pin_within_the_limit_passes() -> None:
    rule = chip_rule(CHIP, ("prev", list(CHIP)), ("pin", shifted(0.015)))
    assert rule.rule == "DR-17" and rule.pinned_run == "pin"
    assert rule.pinned_change_pct is not None
    assert max(abs(c) for c in rule.pinned_change_pct) < STABILITY_LIMIT_PCT
    assert "pinned pin" in rule.reason


def test_pin_over_the_limit_fails_even_when_the_previous_run_agrees() -> None:
    rule = chip_rule(CHIP, ("prev", list(CHIP)), ("pin", shifted(-0.03)))
    assert rule.rule is None
    assert "from the pinned pin" in rule.reason


def test_previous_run_is_still_checked_first() -> None:
    rule = chip_rule(CHIP, ("prev", shifted(0.03)), ("pin", list(CHIP)))
    assert rule.rule is None and "since prev" in rule.reason


def test_no_pin_keeps_the_previous_run_rule() -> None:
    rule = chip_rule(CHIP, ("prev", list(CHIP)), None)
    assert rule.rule == "DR-17" and rule.pinned_run is None and rule.pinned_change_pct is None


def test_fake_runs_have_no_pin(tmp_path: Path) -> None:
    folder = write(dataclasses.replace(QUIET, adc_gain=ADS1_HIGH), SMALL, tmp_path)
    assert c0_report.pinned_for(folder) is None


def test_real_runs_use_the_pinned_file(tmp_path: Path) -> None:
    # The pin in force now is diff4 (DR-29, owner 2026-12-18), so a run taken now is diff4.
    diff4 = dataclasses.replace(QUIET, adc="diff4")
    folder = write(diff4, SMALL, tmp_path / "diff4", fake=False)
    pin = c0_report.pinned_for(folder)
    path = pinned_calibration()
    doc = calibration.read(path)
    assert pin is not None and pin[0] == path.stem
    assert pin[1] == doc.get("stability_gain", doc["chip_gain"])


def test_a_run_of_another_layout_than_the_pin_has_none(tmp_path: Path) -> None:
    """DR-29: an se3 run taken under the diff4 pin has no pin to hold to."""
    folder = write(dataclasses.replace(QUIET, adc_gain=ADS1_HIGH), SMALL, tmp_path, fake=False)
    assert c0_report.pinned_for(folder) is None


def test_a_run_off_the_pin_fails_and_is_not_fitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = two_runs(tmp_path / "raw")
    first_gain = c0_analysis.analyse(*c0_analysis.load(second)).chip_gain
    off = ("PIN", [float(g * (1 + 0.03 / 100)) for g in first_gain])
    monkeypatch.setattr(c0_report, "pinned_for", lambda folder: off)
    result = c0_report.run(second, tmp_path / "results")
    assert result.chip_rule.rule is None and not result.passed
    assert "against the pinned PIN" in c0_report.report(result)
    assert c0.main(["fit", str(second), "--dir", str(tmp_path / "cal")]) == 1


def test_fit_records_the_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    second = two_runs(tmp_path / "raw")
    gain = c0_analysis.analyse(*c0_analysis.load(second)).chip_gain
    monkeypatch.setattr(c0_report, "pinned_for", lambda folder: ("PIN", gain))
    cal_dir = tmp_path / "cal"
    assert c0.main(["fit", str(second), "--dir", str(cal_dir)]) == 0
    doc = json.loads((cal_dir / f"{second.name}.json").read_text())
    assert doc["pinned_run"] == "PIN" and len(doc["pinned_chip_gain_change_pct"]) == 3


def test_rewire_run_fails_against_the_file_pinned_before_the_rewire() -> None:
    """C0 22-19 passed rule 3 against 22-13 but sits about 0.03% from 22-25 (2026-12-17)."""
    folder = paths.RAW_DIR / "C0_2026-12-15T22-19"
    pin_path = calibration.C0_DIR / "C0_2026-12-11T22-25.json"
    gains = calibration.read(pin_path)["chip_gain"]
    assert isinstance(gains, list)
    result = c0_analysis.analyse(
        *c0_analysis.load(folder),
        reference=c0_report.reference_for(folder),
        pinned=(pin_path.stem, [float(g) for g in gains]),
    )
    assert result.chip_rule.change_pct is not None
    assert max(abs(c) for c in result.chip_rule.change_pct) < STABILITY_LIMIT_PCT
    assert result.chip_rule.rule is None and "pinned" in result.chip_rule.reason


def test_accept_pin_shift_passes_only_a_pin_failure() -> None:
    rule = chip_rule(CHIP, ("prev", list(CHIP)), ("pin", shifted(-0.03)), accept_pin_shift=True)
    assert rule.rule == "DR-17" and rule.pin_shift_accepted
    assert "accepted by the owner" in rule.reason
    moved = chip_rule(CHIP, ("prev", shifted(0.03)), ("pin", list(CHIP)), accept_pin_shift=True)
    assert moved.rule is None and not moved.pin_shift_accepted
    within = chip_rule(CHIP, ("prev", list(CHIP)), ("pin", list(CHIP)), accept_pin_shift=True)
    assert within.rule == "DR-17" and not within.pin_shift_accepted


def test_fit_with_accept_pin_shift_writes_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = two_runs(tmp_path / "raw")
    gain = c0_analysis.analyse(*c0_analysis.load(second)).chip_gain
    monkeypatch.setattr(
        c0_report, "pinned_for", lambda folder: ("PIN", [g * (1 + 0.03 / 100) for g in gain])
    )
    cal_dir = tmp_path / "cal"
    assert c0.main(["fit", str(second), "--dir", str(cal_dir)]) == 1
    assert c0.main(["fit", str(second), "--dir", str(cal_dir), "--accept-pin-shift"]) == 0
    doc = json.loads((cal_dir / f"{second.name}.json").read_text())
    assert doc["pin_shift_accepted"] is True and doc["passed"] is True
    assert doc["pinned_run"] == "PIN"


def test_accept_pin_shift_does_not_rescue_a_moved_chip(tmp_path: Path) -> None:
    moved = (1.003,) * 4 + (1.0003,) * 4 + (1.0,) * 4  # ADS #2 moves 0.03% run to run
    second = two_runs(tmp_path / "raw", moved)
    args = ["fit", str(second), "--dir", str(tmp_path / "cal"), "--accept-pin-shift"]
    assert c0.main(args) == 1


def test_results_never_accept_a_pin_shift() -> None:
    """`make results` judges the rewire runs strictly; only `c0 fit` takes the flag."""
    result = c0_report.analyse_folder(paths.RAW_DIR / "C0_2026-12-15T22-19")
    assert not result.chip_rule.pin_shift_accepted
