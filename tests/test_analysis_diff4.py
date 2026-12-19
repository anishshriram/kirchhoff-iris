"""BENCH, the C1 Vos read and ads_check on DR-29 (diff4) runs; se3 runs read as before."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from test_bench import BENCH, NEURON, SMALL, model_of, write

from kiris import channels, paths, runs
from kiris.capture import csv_text
from kiris.clock import local_now
from kiris.convert import IDENTITY, LSB_VOLTS, identity, node_minus_ref
from kiris.experiments import ads_check, bench, bench_analysis, bench_model, bench_report
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument
from kiris.rawdata import RawDataError

DIFF4 = channels.DIFF4
BENCH4 = dataclasses.replace(BENCH, adc="diff4")
PLAN4 = dataclasses.replace(SMALL, adc="diff4")
GROUNDS = (1.5e-3, -2.7e-3, 0.0, 4.0e-3)  # volts, ADS #1-#4


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def analysed(fake: FakeBench, plan: bench.Plan, root: Path) -> bench_analysis.BenchResult:
    folder = write(fake, plan, root)
    run, loaded = bench_analysis.load(folder)
    return bench_analysis.analyse(run, loaded, model_of(fake.neuron), identity(run.layout), "id")


def test_node_minus_ref_by_layout() -> None:
    se3 = np.array([[1000] * 11 + [20_000]])
    rel = node_minus_ref(se3, channels.SE3)
    assert np.isclose(rel["h1"][0], (1000 - 20_000) * LSB_VOLTS)
    assert np.isclose(rel["ref"][0], 20_000 * LSB_VOLTS)
    d4 = np.array([[100 * k for k in range(12)] + [19_990, 20_010, 20_000, 20_020]])
    rel = node_minus_ref(d4, DIFF4)
    assert np.isclose(rel["spare"][0], 1100 * LSB_VOLTS)  # as read, no subtraction
    assert np.isclose(rel["ref"][0], 20_000 * LSB_VOLTS)  # ADS #3's single-ended A3
    assert "ref_1" not in rel
    with pytest.raises(ValueError, match="se3 calibration"):
        node_minus_ref(d4, DIFF4, IDENTITY)


def test_plan_round_trip_and_old_plans() -> None:
    assert bench.Plan.from_json(PLAN4.to_json()) == PLAN4
    doc = json.loads(PLAN4.to_json())
    assert doc["adc"] == "diff4" and doc["channels"] == bench.DIFF4_NODES
    se3 = json.loads(SMALL.to_json())
    assert "adc" not in se3 and se3["channels"] == bench.CHANNELS  # as earlier runs wrote it
    for found in sorted(paths.RAW_DIR.glob("BENCH_*/plan.json")):
        written = json.loads(found.read_text())
        # Plans written before DR-29 have no "adc" key and read as se3; later ones name theirs.
        assert bench.Plan.from_json(found.read_text()).adc == written.get("adc", "se3"), found
    with pytest.raises(ValueError, match="channels"):
        bench.Plan.from_json(json.dumps({**doc, "channels": bench.CHANNELS}))


def test_maps_name_the_same_nodes() -> None:
    se3 = {node: channels.SE3.names[i] for node, i in bench.CHANNELS.items() if node != "ref"}
    assert se3 == bench.SE3_NODES
    assert set(bench.DIFF4_NODES.values()) <= set(DIFF4.names)
    # DR-29: DIV on ADS #4 A2; the op-amp output on ADS #2 A1, beside h on A0.
    place = {
        n: (DIFF4.chip[DIFF4.index(c)], DIFF4.slot[DIFF4.index(c)])
        for n, c in bench.DIFF4_NODES.items()
    }
    assert place["div"] == (3, 2) and place["out"] == (1, 1) and place["h"] == (1, 0)


def test_diff4_sweep_matches_se3_and_ignores_chip_grounds(tmp_path: Path) -> None:
    se3 = analysed(BENCH, SMALL, tmp_path / "se3")
    d4 = analysed(BENCH4, PLAN4, tmp_path / "d4")
    grounded = analysed(
        dataclasses.replace(BENCH4, chip_ground_volts=GROUNDS), PLAN4, tmp_path / "g"
    )
    for result in (d4, grounded):
        assert result.slope_ok and result.off_ok and result.kink_ok and result.out_off_ok
        assert result.slope_error_pct == pytest.approx(se3.slope_error_pct, abs=0.05)
        assert result.off_diff_mv == pytest.approx(se3.off_diff_mv, abs=0.2)
    assert grounded.off_diff_mv == pytest.approx(d4.off_diff_mv, abs=0.05)
    assert grounded.kink_diff_mv == pytest.approx(d4.kink_diff_mv, abs=0.1)
    # se3 with the same grounds: h (ADS #2) minus ref (ADS #3) carries 2.7 mV.
    se3_grounded = analysed(
        dataclasses.replace(BENCH, chip_ground_volts=GROUNDS), SMALL, tmp_path / "s"
    )
    assert se3_grounded.off_diff_mv == pytest.approx(se3.off_diff_mv + 2.7, abs=0.2)


def test_plan_and_run_layouts_must_agree(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="se3 layout"):
        write(BENCH4, SMALL, tmp_path / "a")  # diff4 rounds can't go in an se3 file
    folder = write(BENCH4, PLAN4, tmp_path / "b")
    (folder / "plan.json").write_text(SMALL.to_json())  # a tmp fake run, never data/raw
    with pytest.raises(RawDataError, match=r"plan\.json is se3"):
        bench_analysis.load(folder)


def test_bench_run_command_writes_a_diff4_sweep(tmp_path: Path) -> None:
    assert bench.main(["run", "--input", "x2", "--out", str(tmp_path)]) == 0
    (folder,) = tmp_path.iterdir()
    run, plan = bench_analysis.load(folder)
    assert run.layout is DIFF4 and plan.adc == "diff4" and plan.swept == "x2"


def test_real_diff4_sweep_needs_a_diff4_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = write(BENCH4, PLAN4, tmp_path)
    meta = json.loads((folder / "metadata.json").read_text())
    monkeypatch.setattr(bench_report, "read_metadata", lambda f: {**meta, "fake": False})
    # Under the live bench.json the diff4 pin (owner, 2026-12-18) is in force now.
    assert bench_report.calibration_for(folder)[1] == "C0_2026-12-18T22-34.json"
    # Without a diff4 pin, the newest pin is se3 and the sweep is refused (DR-29).
    doc = json.loads(bench_model.BENCH_FILE.read_text())
    doc["calibration"]["pins"] = [
        p for p in doc["calibration"]["pins"] if p["file"] != "C0_2026-12-18T22-34.json"
    ]
    se3_only = tmp_path / "bench.json"
    se3_only.write_text(json.dumps(doc))
    with pytest.raises(bench_model.BenchModelError, match="pin a diff4 C0 first"):
        bench_report.calibration_for(folder, se3_only)


def c1_run(fake: FakeBench, root: Path) -> Path:
    """A C1-style capture: every DAC at rest, the follower output read against ref."""
    instrument = FakeInstrument(fake)
    instrument.wait_ready()
    version = instrument.version()
    takes = [instrument.meas(20, (2048,) * 4) for _ in range(2)]
    meta = runs.build_metadata(
        experiment="C1",
        when=local_now(),
        version=version,
        boards=sorted(fake.boards),
        power=runs.FAKE_POWER,
        n_avg=20,
        notes="",
        fake=True,
    )
    log = "\n".join(line.format() for line in instrument.log) + "\n"
    return runs.write_run(
        root, meta, {"serial.log": log, "meas.csv": csv_text(takes, version.layout)}
    )


def test_vos_from_a_diff4_c1_run(tmp_path: Path) -> None:
    quiet = dataclasses.replace(BENCH4, noise_counts=0.0, chip_ground_volts=GROUNDS)
    folder = c1_run(quiet, tmp_path)
    vos = bench_model.vos_from_run(folder, "h1", identity(DIFF4))
    rest = np.full(3, 2048 * quiet.vcc / 4096 - quiet.vcc / 2)
    assert vos == pytest.approx(NEURON.nodes(rest)["h"], abs=LSB_VOLTS)
    with pytest.raises(bench_model.BenchModelError, match="DR-29"):
        bench_model.vos_from_run(folder, "h1", IDENTITY)


def test_ads_check_reads_diff4_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    quiet = dataclasses.replace(BENCH4, noise_counts=1.0)
    a = c1_run(quiet, tmp_path)
    b = c1_run(dataclasses.replace(quiet, seed=1), tmp_path)
    takes, layout = ads_check.load_takes([a])
    assert layout is DIFF4
    g = ads_check.gap(takes, "h1", "h2", None, layout)
    expected = (NEURON.nodes(np.full(3, 2048 * quiet.vcc / 4096 - quiet.vcc / 2))["h"]) * 1e3
    assert g.a_minus_ref == pytest.approx(expected, abs=0.1)
    # By default the pin in force (diff4 since 2026-12-18, DR-29) converts them.
    assert ads_check.main(["--before", str(a), "--swapped", str(b), "--b", "h2"]) == 0
    out = capsys.readouterr().out
    assert "before C0" in out and "raw only" not in out
    # A C0 file of another layout: the C0 rows are left out, with a note.
    se3_pin = paths.DATA_DIR / "calibration" / "C0" / "C0_2026-12-17T18-06.json"
    args = ["--before", str(a), "--swapped", str(b), "--b", "h2", "--calibration", str(se3_pin)]
    assert ads_check.main(args) == 0
    out = capsys.readouterr().out
    assert "raw only" in out and "before C0" not in out
    se3 = c1_run(dataclasses.replace(BENCH, noise_counts=1.0), tmp_path)
    with pytest.raises(ValueError, match="mix ADC layouts"):
        ads_check.load_takes([a, se3])
    assert ads_check.main(["--before", str(a), "--swapped", str(se3), "--b", "h2"]) == 2
