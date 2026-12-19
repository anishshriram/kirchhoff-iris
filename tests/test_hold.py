"""DR-30: the hold before C1 judges node - ref on the wired nodes, blocks C1, warns elsewhere."""

import json
from pathlib import Path

import numpy as np
import pytest

from kiris import capture, channels, hold, rawdata, runs
from kiris.convert import LSB_VOLTS, identity
from kiris.experiments import bench_model
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument, Instrument

DIFF4, SE3 = channels.DIFF4, channels.SE3
MV = 1e-3 / LSB_VOLTS  # codes per mV


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def flat(layout: channels.Layout, rounds: int = 200) -> np.ndarray:
    """Hold rounds with every channel at a steady 1000 codes (node order)."""
    return np.full((rounds, layout.width), 1000.0)


def test_moving_pp_of_steady_step_and_short_input() -> None:
    assert hold.moving_pp(np.full(50, 3.0)) == 0.0
    step = np.r_[np.zeros(100), np.ones(100)]
    assert hold.moving_pp(step, 20) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least 20"):
        hold.moving_pp(np.zeros(19))


def test_a_drifting_wired_node_fails_and_unused_channels_are_skipped() -> None:
    codes = flat(DIFF4)
    codes[:, DIFF4.index("h1")] += np.linspace(0, 1.0 * MV, 200)  # 1 mV ramp on h
    codes[:, DIFF4.index("x4")] += np.linspace(0, 500 * MV, 200)  # floating, unused
    result = hold.judge(codes, DIFF4, blocking=True)
    assert set(result.pp_mv) == {"x1", "x2", "x3", "h1", "h2"}
    assert result.failing == ["h1"] and not result.ok
    assert result.pp_mv["h1"] == pytest.approx(0.9, abs=0.02)  # the means span 181 rounds
    assert "blocks this run" in result.summary()


def test_l1_judges_its_own_h_nodes_and_floating_x_is_skipped() -> None:
    """C1-L1 (CHECK 17-14 wiring): h1-h4 on slots 4, 5, 6 and 11; x1-x3 float."""
    assert hold.wired_nodes(DIFF4, ["IO", "L1"]) == ("h1", "h2", "h3", "h4")
    assert hold.wired_nodes(DIFF4, ["IO", "L1", "L2"])[-3:] == ("y1", "y2", "y3")
    assert hold.wired_nodes(DIFF4, ["IO", "BENCH"]) == hold.WIRED_NODES["diff4"]
    assert [DIFF4.chip[DIFF4.index(n)] * 3 + DIFF4.slot[DIFF4.index(n)] + 1 for n in
            hold.L1_NODES] == [4, 5, 6, 11]  # fmt: skip
    codes = flat(DIFF4)
    codes[:, :3] += np.linspace(0, 3.0 * MV, 200)[:, None]  # x1-x3 floating, 3 mV wander
    nodes = hold.wired_nodes(DIFF4, ["IO", "L1"])
    assert hold.judge(codes, DIFF4, blocking=True, nodes=nodes).ok
    codes[:, DIFF4.index("h4")] += np.linspace(0, 1.0 * MV, 200)
    assert hold.judge(codes, DIFF4, blocking=True, nodes=nodes).failing == ["h4"]


def test_absolute_ref_movement_is_not_judged() -> None:
    """se3: ref and every node move together by 6 mV; node - ref is steady."""
    codes = flat(SE3) + np.linspace(0, 6.0 * MV, 200)[:, None]
    result = hold.judge(codes, SE3, blocking=False)
    assert result.ok and max(result.pp_mv.values()) < 1e-6
    assert set(result.pp_mv) == {"x1", "x2", "x3", "h1", "h4"}


def test_steps_just_over_and_under_the_limit() -> None:
    # Bracketing the limit: a step of exactly 0.5 mV lands on either side of it by
    # floating-point rounding, which differs between numpy builds.
    for step_mv, failing in ((0.51, ["h2"]), (0.49, [])):
        codes = flat(DIFF4)
        codes[:100, DIFF4.index("h2")] += step_mv * MV
        assert hold.judge(codes, DIFF4, blocking=False).failing == failing


def test_only_c1_is_blocking() -> None:
    assert hold.is_blocking("C1") and not hold.is_blocking("E1") and not hold.is_blocking("CHECK")


def test_metadata_entry_validates_and_bad_ones_are_refused() -> None:
    entry = hold.judge(flat(DIFF4), DIFF4, blocking=True).as_metadata(take=1)
    meta = {**_valid_meta(), "hold": entry}
    assert runs.validate(meta) == []
    for broken in ({**entry, "take": 0}, {**entry, "ok": "yes"}, {**entry, "rounds": 10}, []):
        assert runs.validate({**meta, "hold": broken}), broken


def _valid_meta() -> dict[str, object]:
    return {
        "run_id": "C1_2026-12-18T23-27",
        "experiment": "C1",
        "date": "2026-12-18T23:27:00-05:00",
        "kiris_git": "0" * 40,
        "firmware_git": "0" * 40,
        "placement_version": None,
        "calibration_version": None,
        "boards_present": ["IO"],
        "power": runs.FAKE_POWER,
        "adc": {"gain": "GAIN_ONE", "sps": 128, "n_avg": 20, "mode": "diff4"},
        "settle_ms": 5,
        "notes": "",
        "firmware_ver": "VER",
        "firmware_matches_repo": None,
        "fake": True,
    }


def use_fake(monkeypatch: pytest.MonkeyPatch, bench: FakeBench) -> None:
    def opened(port: str | None) -> Instrument:
        instrument = FakeInstrument(bench)
        instrument.wait_ready()
        return instrument

    monkeypatch.setattr(capture, "open_instrument", opened)


def c1(tmp_path: Path, *extra: str, experiment: str = "C1") -> tuple[int, Path | None]:
    args = ["meas", "20", "--set", "2048", "2048", "2048", "2048", "--takes", "2"]
    args += ["--experiment", experiment, "--out", str(tmp_path), *extra]
    code = capture.main(args, pause=lambda take: None)
    folders = sorted(tmp_path.iterdir())
    return code, folders[-1] if folders else None


QUIET = FakeBench(adc="diff4", noise_counts=0.5)  # about the real C1's 0.2 mV per round
NOISY = FakeBench(adc="diff4", noise_counts=5.0)  # the default fake: wanders over 0.5 mV


def test_c1_takes_the_hold_first_and_vos_skips_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake(monkeypatch, QUIET)
    code, folder = c1(tmp_path)
    assert code == 0 and folder is not None
    run = rawdata.load_meas_run(folder, frozenset({"diff4"}))
    assert run.meta["hold"]["ok"] is True and run.meta["hold"]["blocking"] is True
    assert run.hold_take == 1 and [len(t) for t in run.takes] == [hold.HOLD_ROUNDS, 20, 20]
    assert run.settings[0][:4] == hold.REST_CODES
    assert [len(t) for t in run.measured_takes] == [20, 20]
    vos = bench_model.vos_from_run(folder, "h1", identity(DIFF4))
    expected = np.concatenate(run.takes[1:])[:, DIFF4.index("h1")].mean() * LSB_VOLTS
    assert vos == pytest.approx(expected)


def test_c1_on_l1_records_the_h_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_fake(monkeypatch, QUIET)
    code, folder = c1(tmp_path, "--boards", "IO", "L1")
    assert code == 0 and folder is not None
    meta = rawdata.read_metadata(folder)
    assert list(meta["hold"]["pp_mv"]) == ["h1", "h2", "h3", "h4"]


def test_a_failed_hold_blocks_c1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_fake(monkeypatch, NOISY)
    code, folder = c1(tmp_path)
    assert code == 1 and folder is not None
    run = rawdata.load_meas_run(folder, frozenset({"diff4"}))
    assert [len(t) for t in run.takes] == [hold.HOLD_ROUNDS] and run.measured_takes == ()
    assert run.meta["hold"]["ok"] is False and "hold failed" in str(run.meta["notes"])
    assert "no C1 takes" in capsys.readouterr().err


def test_a_failed_hold_only_warns_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_fake(monkeypatch, NOISY)
    code, folder = c1(tmp_path, "--hold", "200", experiment="E1")
    assert code == 0 and folder is not None
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["hold"]["ok"] is False and meta["hold"]["blocking"] is False
    run = rawdata.load_meas_run(folder, frozenset({"diff4"}))
    assert [len(t) for t in run.measured_takes] == [20, 20]
    assert "warning only" in capsys.readouterr().err


def test_runs_without_hold_are_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_fake(monkeypatch, NOISY)
    code, folder = c1(tmp_path, experiment="E1")
    assert code == 0 and folder is not None
    run = rawdata.load_meas_run(folder, frozenset({"diff4"}))
    assert "hold" not in run.meta and run.hold_take is None
    assert run.measured_takes == run.takes


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["meas", "20", "--set", "2048", "2048", "2048", "2048", "--experiment", "C1",
          "--hold", "100"], "at least 200"),
        (["meas", "20", "--set", "2048", "2048", "2048", "2048", "--experiment", "E1",
          "--hold", "10"], "at least 20"),
        (["jig", "20", "--experiment", "E0", "--hold", "200"], "MEAS runs"),
    ],
)  # fmt: skip
def test_hold_arguments_are_checked(
    args: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert capture.main(args, pause=lambda take: None) == 2
    assert message in capsys.readouterr().err
