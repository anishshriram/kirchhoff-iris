"""DR-17 second amendment (owner, 2026-12-17): `c0 fit --accept-chip-shift REASON`."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_c0 import two_runs

from kiris.experiments import c0, c0_report
from kiris.experiments.c0_rule import chip_rule

CHIP = np.array([0.99713, 1.00032, 1.00020])
REASON = "DR-27 removed the A0 dip"


def shifted(pct: float) -> list[float]:
    return [float(g * (1 + pct / 100)) for g in CHIP]


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def test_reason_passes_a_previous_run_and_pin_failure_and_is_recorded() -> None:
    rule = chip_rule(
        CHIP, ("prev", shifted(0.03)), ("pin", shifted(0.03)), accept_chip_shift=REASON
    )
    assert rule.rule == "DR-17" and rule.chip_shift_accepted == REASON
    assert REASON in rule.reason and "since prev" in rule.reason and "pinned pin" in rule.reason
    assert rule.change_pct is not None and rule.pinned_change_pct is not None


def test_reason_is_unused_when_the_gains_are_stable() -> None:
    rule = chip_rule(CHIP, ("prev", list(CHIP)), ("pin", list(CHIP)), accept_chip_shift=REASON)
    assert rule.rule == "DR-17" and rule.chip_shift_accepted is None


def test_reason_does_not_rescue_ads2_and_ads3_disagreeing() -> None:
    chip = np.array([0.99713, 1.00032, 0.99800])  # ADS #2 vs #3: 0.23%
    rule = chip_rule(chip, ("prev", list(CHIP)), None, accept_chip_shift=REASON)
    assert rule.rule is None and rule.chip_shift_accepted is None


def test_blank_reason_is_refused() -> None:
    with pytest.raises(ValueError, match="needs a reason"):
        chip_rule(CHIP, ("prev", shifted(0.03)), None, accept_chip_shift="  ")


def test_fit_records_the_reason_and_results_honour_it(tmp_path: Path) -> None:
    moved = (1.003,) * 4 + (1.0003,) * 4 + (1.0,) * 4  # ADS #2 moves 0.03% run to run
    second = two_runs(tmp_path / "raw", moved)
    cal = tmp_path / "cal"
    assert c0.main(["fit", str(second), "--dir", str(cal)]) == 1
    assert c0.main(["fit", str(second), "--dir", str(cal), "--accept-chip-shift", " "]) == 1
    assert c0.main(["fit", str(second), "--dir", str(cal), "--accept-chip-shift", REASON]) == 0
    doc = json.loads((cal / f"{second.name}.json").read_text())
    assert doc["chip_shift_accepted"] == REASON and doc["passed"] is True
    assert c0_report.accepted_chip_shift(second, cal) == REASON
    assert c0_report.accepted_chip_shift(second, tmp_path / "none") is None
