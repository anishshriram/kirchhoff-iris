"""DR-32: Vos read at the op-amp's (-) input during each BENCH sweep."""

import json
from pathlib import Path

import numpy as np
import pytest

from kiris import calibration, runs
from kiris.clock import local_now
from kiris.convert import IDENTITY, node_minus_ref
from kiris.experiments import bench, bench_model
from kiris.experiments.bench_model import BenchModelError, minus_vos, vos_from_sweep, vos_run_for
from kiris.fake_firmware import FakeBench
from kiris.fake_neuron import BenchNeuron
from kiris.instrument import FakeInstrument
from kiris.rawdata import load_meas_run

NEURON = BenchNeuron(rf=10_022.0, weights=(9_960.0, 10_000.0, 10_009.0), vos=3.3e-3)
BENCH = FakeBench(boards=frozenset({"IO", "JIG", "BENCH"}), wiring="bench", neuron=NEURON)
SMALL = bench.Plan(swept="x1", coarse=(1240, 2890, 50), fine=(1980, 2060, 10), rounds=10)


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def sweep(root: Path) -> Path:
    instrument = FakeInstrument(BENCH)
    instrument.wait_ready()
    version = instrument.version()
    takes, _ = bench.acquire(instrument, SMALL)
    meta = runs.build_metadata(
        experiment=bench.EXPERIMENT,
        when=local_now(),
        version=version,
        boards=sorted(BENCH.boards),
        power=runs.FAKE_POWER,
        n_avg=SMALL.rounds,
        notes="sweep x1",
        fake=True,
    )
    return runs.write_run(root, meta, bench.run_files(instrument, SMALL, takes))


def test_only_on_side_takes_count() -> None:
    h = np.array([-0.4, 0.0, 0.019, 0.199, 0.2, 0.9])
    minus = np.array([9e-3, 9e-3, 9e-3, 9e-3, 1.0e-3, 1.5e-3])
    assert minus_vos(h, minus) == pytest.approx(1.25e-3)  # the last two only
    with pytest.raises(BenchModelError, match="no take"):
        minus_vos(h[:4], minus[:4])


def test_sweep_column_is_averaged_over_its_on_side_takes(tmp_path: Path) -> None:
    folder = sweep(tmp_path)
    run = load_meas_run(folder, frozenset({"se3", "diff4"}))
    h_col = SMALL.nodes["h"]
    h, minus = [], []
    for point in range(len(SMALL.sequence)):
        rel = node_minus_ref(run.takes[SMALL.fitted_take(point) - 1], run.layout, IDENTITY)
        h.append(float(np.mean(rel[h_col])))
        minus.append(float(np.mean(rel["x4"])))
    on = np.array(h) >= 0.2
    assert 0 < on.sum() < len(h)  # the sweep has both sides
    assert vos_from_sweep(folder, "x4", IDENTITY) == pytest.approx(
        float(np.mean(np.array(minus)[on]))
    )


def test_refuses_a_run_that_is_not_a_sweep(tmp_path: Path) -> None:
    folder = sweep(tmp_path)
    meta = json.loads((folder / "metadata.json").read_text())
    other = tmp_path / "other" / folder.name.replace("BENCH", "C1")
    other.mkdir(parents=True)
    for f in folder.iterdir():
        (other / f.name).write_bytes(f.read_bytes())
    (other / "metadata.json").write_text(
        json.dumps({**meta, "experiment": "C1", "run_id": other.name})
    )
    with pytest.raises(BenchModelError, match="not a BENCH sweep"):
        vos_from_sweep(other, "x4", IDENTITY)


def test_dated_history_keeps_older_sweeps_on_their_follower_vos() -> None:
    assert vos_run_for("BENCH_2026-12-17T20-04")[0] == "C1_2026-12-17T19-49"
    assert vos_run_for("BENCH_2026-12-18T23-40")[0] == "C1_2026-12-17T19-49"
    assert vos_run_for("BENCH_2026-12-19T00-54") == ("BENCH_2026-12-19T00-54", "x4", "minus")
    assert vos_run_for()[0] == "BENCH_2026-12-19T00-49"


@pytest.mark.parametrize(("run_id", "mv"), [("00-49", 1.256), ("00-54", 1.256), ("00-59", 1.254)])
def test_committed_sweeps_give_their_own_minus_node_vos(run_id: str, mv: float) -> None:
    rid = f"BENCH_2026-12-19T{run_id}"
    cal = calibration.load_c0(bench_model.model_calibration(run_id=rid))
    model = bench_model.load(cal, run_id=rid)
    assert model.vos_run == rid
    assert model.vos * 1e3 == pytest.approx(mv, abs=0.002)
