"""ADS #2 diagnostic: the channel and wire parts of a gap between two channels on one node."""

from pathlib import Path

import numpy as np
import pytest

from kiris import capture, paths
from kiris.convert import CHANNEL_NAMES, IDENTITY, LSB_VOLTS, IntArray
from kiris.experiments import ads_check
from kiris.experiments.ads_check import gap, split

A, B, REF = (CHANNEL_NAMES.index(n) for n in ("h1", "h4", "ref"))
NODE_V, REF_V = 2.5052, 2.5000
SE3_PIN = paths.DATA_DIR / "calibration" / "C0" / "C0_2026-12-17T18-06.json"


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def takes(a_err_mv: float, b_err_mv: float, n: int = 3, seed: int = 0) -> list[IntArray]:
    """n takes of 50 rounds: h1 and h4 on one node, each with its own error, plus noise."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        volts = np.full((50, len(CHANNEL_NAMES)), REF_V)
        volts[:, A] = NODE_V + a_err_mv / 1e3
        volts[:, B] = NODE_V + b_err_mv / 1e3
        volts += rng.normal(0, 0.5e-3, volts.shape)
        out.append(np.rint(volts / LSB_VOLTS).astype(np.int64))
    return out


def test_gap_reads_each_channel_against_ref() -> None:
    g = gap(takes(4.6, 0.0), "h1", "h4", IDENTITY)
    assert g.a_minus_ref == pytest.approx(5.2 + 4.6, abs=0.2)
    assert g.b_minus_ref == pytest.approx(5.2, abs=0.2)
    assert g.a_minus_b == pytest.approx(4.6, abs=0.2)
    assert g.takes == 3 and 0 < g.a_minus_b_se < 0.3


def test_a_channel_offset_keeps_its_sign_after_the_swap() -> None:
    # The error sits in ADS #2 A0: whatever wire is on it, A0 reads 4.6 mV high.
    s = split(gap(takes(4.6, 0.0), "h1", "h4"), gap(takes(4.6, 0.0, seed=1), "h1", "h4"))
    assert s.channel == pytest.approx(4.6, abs=0.2) and abs(s.wire) < 0.2
    assert s.verdict.startswith("channel")


def test_a_wiring_fault_follows_the_wire() -> None:
    # The error rides on the wire that was on A0; after the swap it is on A3.
    s = split(gap(takes(4.6, 0.0), "h1", "h4"), gap(takes(0.0, 4.6, seed=1), "h1", "h4"))
    assert s.wire == pytest.approx(4.6, abs=0.2) and abs(s.channel) < 0.2
    assert s.verdict.startswith("wire")


def test_both_parts_and_neither() -> None:
    both = split(gap(takes(3.0, 0.0), "h1", "h4"), gap(takes(1.0, 0.0, seed=1), "h1", "h4"))
    assert both.channel == pytest.approx(2.0, abs=0.2) and both.wire == pytest.approx(1.0, abs=0.2)
    assert both.verdict.startswith("both")
    quiet = split(gap(takes(0.1, 0.0), "h1", "h4"), gap(takes(0.1, 0.0, seed=1), "h1", "h4"))
    assert quiet.verdict.startswith("neither")


def test_one_take_per_side_uses_the_floor_only() -> None:
    s = split(gap(takes(1.0, 0.0, n=1), "h1", "h4"), gap(takes(1.0, 0.0, n=1, seed=1), "h1", "h4"))
    assert np.isnan(s.se) and s.verdict.startswith("channel")


def test_command_runs_on_fake_meas_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for _ in range(2):
        args = ["meas", "5", "--set", "2048", "2048", "2048", "2048", "--takes", "2"]
        args += ["--experiment", "ADS", "--out", str(tmp_path)]
        assert capture.main(args, pause=lambda take: None) == 0
    first, second = sorted(tmp_path.iterdir())
    # The fake capture writes se3 runs; taken now, they fall under the diff4 pin
    # (DR-29), so name an se3 C0 file.
    args = ["--before", str(first), "--swapped", str(second), "--dmm-mv", "5.0"]
    code = ads_check.main([*args, "--calibration", str(SE3_PIN)])
    assert code == 0
    out = capsys.readouterr().out
    assert "before C0" in out and "vs DMM" in out and "channel" in out


def test_old_se3_runs_keep_their_pin(capsys: pytest.CaptureFixture[str]) -> None:
    """DR-26: by default a run is converted with the pin in force when it was taken."""
    before, swapped = (paths.RAW_DIR / f"C1_2026-12-17T{t}" for t in ("21-23", "21-29"))
    assert ads_check.main(["--before", str(before), "--swapped", str(swapped)]) == 0
    out = capsys.readouterr().out
    assert "before C0" in out and "raw only" not in out
