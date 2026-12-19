"""The fake Uno in the DR-29 layout, run files in node order, and old runs still loading."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kiris import channels, circuit, paths, rawdata, runs, weights_file
from kiris import positions as pos
from kiris.capture import csv_text
from kiris.clock import local_now
from kiris.convert import LSB_VOLTS, network_units, ref_volts
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument, Measurement

GROUNDS = (1.5e-3, -2.7e-3, 0.0, 4.0e-3)  # volts, ADS #1-#4
SETTING = (1593, 2253, 1340, 1297)
BOARDS = frozenset({"IO", "L1", "L2"})


def measure(bench: FakeBench, rounds: int = 3) -> tuple[FakeInstrument, Measurement]:
    instrument = FakeInstrument(bench)
    instrument.wait_ready()
    return instrument, instrument.meas(rounds, SETTING)


def model_nodes(vcc: float = 4.96) -> np.ndarray:
    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    params = circuit.CircuitParams(
        ohms={p.id: p.ideal_ohms for p in positions},
        vos=dict.fromkeys(pos.OPAMPS, 0.0),
        v_ref=vcc / 2,
        v_5v=vcc,
    )
    x = np.array([[vcc * c / 4096 for c in SETTING]]) - vcc / 2
    nodes = circuit.simulate(positions, params, x)
    return np.concatenate([nodes.x[0], nodes.h[0], nodes.y[0]])


def test_diff4_rounds_are_node_minus_ref_and_ignore_chip_grounds() -> None:
    quiet = FakeBench(boards=BOARDS, adc="diff4", noise_counts=0.0)
    instrument, take = measure(dataclasses.replace(quiet, chip_ground_volts=GROUNDS))
    assert instrument.version().layout is channels.DIFF4
    assert all(len(r) == 16 for r in take.rounds)
    node = channels.wire_to_node(take.rounds, channels.DIFF4)
    assert np.abs(network_units(node, channels.DIFF4)[0] - model_nodes()).max() <= LSB_VOLTS
    # The chip grounds cancel in every differential code...
    _, flat = measure(quiet)
    flat_node = channels.wire_to_node(flat.rounds, channels.DIFF4)
    assert np.array_equal(node[:, :12], flat_node[:, :12])
    # ...and show in the single-ended refs, one per chip.
    shift = ref_volts(flat_node, channels.DIFF4) - ref_volts(node, channels.DIFF4)
    assert np.allclose(shift, GROUNDS, atol=LSB_VOLTS)
    assert np.allclose(ref_volts(flat_node, channels.DIFF4), 2.48, atol=LSB_VOLTS)


def test_se3_codes_carry_the_chip_grounds() -> None:
    """Why DR-29: single-ended reads on different chips differ by their ground offsets."""
    quiet = FakeBench(boards=BOARDS, noise_counts=0.0)
    _, flat = measure(quiet)
    _, shifted = measure(dataclasses.replace(quiet, chip_ground_volts=GROUNDS))
    diff = (np.array(flat.rounds) - np.array(shifted.rounds))[0] * LSB_VOLTS
    assert np.allclose(diff, np.repeat(GROUNDS[:3], 4), atol=LSB_VOLTS)


def test_diff4_c0_harness_and_unwired_inputs() -> None:
    bench = FakeBench(wiring="c0", adc="diff4", noise_counts=0.0, vcc=5.0)
    instrument = FakeInstrument(bench)
    instrument.wait_ready()
    take = instrument.meas_spare(1, 3000)
    node = channels.wire_to_node(take.rounds, channels.DIFF4)[0]
    assert np.allclose(node[:12] * LSB_VOLTS, 5.0 * 3000 / 4096 - 2.5, atol=LSB_VOLTS)
    assert np.allclose(node[12:] * LSB_VOLTS, 2.5, atol=LSB_VOLTS)  # A3s on the ref node
    # IO alone: nothing is wired, every input floats.
    _, idle = measure(FakeBench(adc="diff4", boards=frozenset({"IO"}), noise_counts=0.0), 1)
    assert set(idle.rounds[0][12:]) == {4500}


def test_bench_rules_for_diff4() -> None:
    with pytest.raises(ValueError, match="x4 to ADS #1 A3"):
        FakeBench(wiring="e1a", adc="diff4")
    with pytest.raises(ValueError, match="16 values"):
        FakeBench(adc="diff4", adc_gain=(1.0,) * 12)
    with pytest.raises(ValueError, match="chip_ground_volts"):
        FakeBench(chip_ground_volts=(0.0,) * 3)
    gains = tuple(1.0 + 0.01 * (n == "h4") for n in channels.DIFF4.names)
    _, plain = measure(FakeBench(boards=BOARDS, adc="diff4", noise_counts=0.0))
    _, gained = measure(FakeBench(boards=BOARDS, adc="diff4", noise_counts=0.0, adc_gain=gains))
    a, b = (channels.wire_to_node(t.rounds, channels.DIFF4)[0] for t in (plain, gained))
    k = channels.DIFF4.index("h4")  # gains are given in node order
    assert abs(b[k] - a[k] * 1.01) <= 1 and np.array_equal(np.delete(a, k), np.delete(b, k))


def write_run(tmp_path: Path, bench: FakeBench) -> tuple[Path, list[Measurement]]:
    instrument = FakeInstrument(bench)
    instrument.wait_ready()
    version = instrument.version()
    takes = [instrument.meas(3, SETTING), instrument.meas(2, (2048,) * 4)]
    meta = runs.build_metadata(
        experiment="E1",
        when=local_now(),
        version=version,
        boards=sorted(bench.boards),
        power=runs.FAKE_POWER,
        n_avg=3,
        notes="",
        fake=True,
    )
    log = "\n".join(line.format() for line in instrument.log) + "\n"
    files = {"serial.log": log, "meas.csv": csv_text(takes, version.layout)}
    return runs.write_run(tmp_path, meta, files), takes


def test_diff4_run_folder_round_trip(tmp_path: Path) -> None:
    folder, takes = write_run(
        tmp_path, FakeBench(boards=BOARDS, adc="diff4", chip_ground_volts=GROUNDS)
    )
    meta = rawdata.read_metadata(folder)
    assert isinstance(meta["adc"], dict) and meta["adc"]["mode"] == "diff4"
    header = (folder / "meas.csv").read_text().splitlines()[0]
    assert header == rawdata.MEAS_SETTINGS + ",".join(channels.DIFF4.names)
    run = rawdata.load_meas_run(folder, frozenset({"diff4"}))
    assert run.layout is channels.DIFF4
    for stored, take in zip(run.takes, takes, strict=True):
        assert np.array_equal(stored, channels.wire_to_node(take.rounds, channels.DIFF4))
    # se3 analyses refuse it rather than misreading 16 columns.
    with pytest.raises(rawdata.RawDataError, match="diff4 run"):
        rawdata.load_meas_run(folder)


def test_se3_run_folder_is_unchanged(tmp_path: Path) -> None:
    folder, takes = write_run(tmp_path, FakeBench(boards=BOARDS))
    assert (folder / "meas.csv").read_text().splitlines()[0] == rawdata.MEAS_HEADER
    run = rawdata.load_meas_run(folder)
    assert run.layout is channels.SE3
    assert np.array_equal(run.takes[0], np.array(takes[0].rounds))


def test_csv_refuses_rounds_of_the_wrong_layout() -> None:
    _, take = measure(FakeBench(boards=BOARDS, adc="diff4"), 1)
    with pytest.raises(ValueError, match="se3 layout"):
        csv_text([take])


RAW_MEAS = sorted(p.parent for p in paths.RAW_DIR.glob("*/meas.csv"))


@pytest.mark.parametrize("folder", RAW_MEAS, ids=[p.name for p in RAW_MEAS])
def test_every_raw_meas_run_still_loads(folder: Path) -> None:
    # DR-29: real diff4 runs exist now; each run loads in the layout its metadata
    # names, and every run that names none is still read as se3, unchanged.
    mode = rawdata.read_metadata(folder).get("adc", {}).get("mode", "se3")
    try:
        run = rawdata.load_meas_run(folder, frozenset({"se3", "diff4"}))
    except rawdata.IncompleteRunError:
        return
    if mode == "diff4":
        assert run.layout is channels.DIFF4
        assert all(t.shape[1] == len(channels.DIFF4.names) for t in run.takes)
    else:
        assert run.layout is channels.SE3 and all(t.shape[1] == 12 for t in run.takes)
