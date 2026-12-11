"""The fake Uno answers like firmware d2b8062 and its nodes follow the circuit model."""

import numpy as np
import pytest

from kiris import circuit, paths, protocol, weights_file
from kiris import positions as pos
from kiris.convert import LSB_VOLTS, jig_ratio
from kiris.fake_firmware import FakeBench, FakeFirmware


def lines_after(fw: FakeFirmware, command: str) -> list[str]:
    fw.write_line(command)
    out: list[str] = []
    while (line := fw.read_line(0.5)) is not None:
        out.append(line)
    return out


def ready(fw: FakeFirmware) -> None:
    assert fw.read_line(5.0) == "READY kirchhoff_iris 0000000"


def test_ready_ver_ping_and_errors() -> None:
    fw = FakeFirmware()
    ready(fw)
    (ver,) = lines_after(fw, "VER")
    assert isinstance(protocol.parse_line(ver), protocol.Version)
    assert "dac_mux=0,1,4,5,6" in ver
    assert lines_after(fw, "PING") == ["OK PING"]
    assert lines_after(fw, "PING x") == ["ERR PING takes no arguments"]
    assert lines_after(fw, "FOO") == ["ERR unknown command"]
    assert lines_after(fw, "SET 1 2 3") == ["ERR SET needs 4 codes 0-4095"]
    assert lines_after(fw, "CH 2 100") == ["ERR no DAC on that mux channel (DR-11: 0 1 4 5 6)"]
    assert lines_after(fw, "MEAS 0") == ["ERR needs a round count 1-10000"]


def test_failsafe_fires_three_seconds_after_the_last_command() -> None:
    fw = FakeFirmware()
    ready(fw)
    assert lines_after(fw, "CH 6 2500") == ["OK CH"]
    assert fw.dac[6] == 2500
    assert fw.read_line(2.0) is None  # silence, not yet 3 s
    assert fw.read_line(2.0) == "FAILSAFE"
    assert fw.dac == dict.fromkeys(protocol.DAC_MUX_CHANNELS, 2048)
    assert fw.read_line(10.0) is None  # fires once, not again


@pytest.mark.parametrize(("command", "restarts"), [("PING", True), ("BOGUS", False)])
def test_only_valid_commands_restart_the_timer(command: str, restarts: bool) -> None:
    fw = FakeFirmware()
    ready(fw)
    fw.write_line("CH 6 2500")
    assert fw.read_line(0.1) == "OK CH"
    fw.advance(2.5)
    fw.write_line(command)
    fw.read_line(0.1)  # OK PING or ERR unknown command
    assert (fw.read_line(1.0) == "FAILSAFE") is not restarts  # 3 s after CH vs after PING


def test_jig_ratio_and_ground_offset() -> None:
    bench = FakeBench(noise_counts=0.0, r_gold=9965.0, r_test=4990.0)
    fw = FakeFirmware(bench)
    ready(fw)
    lines_after(fw, "CH 6 2500")
    out = lines_after(fw, "JIG 3")
    assert out[-1] == "END JIG 3 0"
    rounds = [protocol.parse_line(line) for line in out[:-1]]
    codes = np.array([r.codes for r in rounds if isinstance(r, protocol.Round)])
    assert codes[0, 0] == round(4.96 * 2500 / 4096 / LSB_VOLTS) - 13  # top, VCC 4.96
    assert codes[0, 2] == -13  # bottom node: ground offset
    assert jig_ratio(codes)[0] == pytest.approx(4990 / 9965, rel=2e-4)  # code rounding


def test_unwired_channels_float() -> None:
    fw = FakeFirmware(FakeBench(noise_counts=0.0))
    ready(fw)
    (d, _end) = lines_after(fw, "MEAS 1")
    reply = protocol.parse_line(d)
    assert isinstance(reply, protocol.Round)
    assert reply.codes[:8] == (4500,) * 8  # no L1: x and h float
    assert reply.codes[11] == 4500  # no ref yet


def test_nodes_follow_the_circuit_model() -> None:
    bench = FakeBench(boards=frozenset({"IO", "L1", "L2"}), noise_counts=0.0)
    fw = FakeFirmware(bench)
    ready(fw)
    codes = (1593, 2253, 1340, 1297)
    lines_after(fw, "SET " + " ".join(map(str, codes)))
    (d, _end) = lines_after(fw, "MEAS 1")
    reply = protocol.parse_line(d)
    assert isinstance(reply, protocol.Round)
    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    params = circuit.CircuitParams(
        ohms={p.id: p.ideal_ohms for p in positions},
        vos=dict.fromkeys(pos.OPAMPS, 0.0),
        v_ref=2.48,
        v_5v=4.96,
    )
    x = np.array([[4.96 * c / 4096 for c in codes]]) - 2.48
    nodes = circuit.simulate(positions, params, x)
    expected = np.concatenate([nodes.x[0], nodes.h[0], nodes.y[0], [0.0]]) + 2.48
    assert np.abs(np.array(reply.codes) - expected / LSB_VOLTS).max() <= 0.5


def test_error_mid_measurement() -> None:
    fw = FakeFirmware(FakeBench(error_after_rounds=2))
    ready(fw)
    out = lines_after(fw, "JIG 5")
    assert len(out) == 3 and out[-1] == "ERR ADC read failed"


def test_bench_rules() -> None:
    with pytest.raises(ValueError):
        FakeBench(boards=frozenset({"IO", "JIG", "L2"}))  # both use ADS #3 A0-A2
    with pytest.raises(ValueError):
        FakeBench(boards=frozenset({"L1"}))  # no IO board
