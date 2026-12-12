"""Running LTspice and reading its output; the real run is skipped without LTspice."""

from pathlib import Path

import numpy as np
import pytest

from kiris import ltspice, spice

FIXTURES = Path(__file__).parent / "fixtures" / "ltspice"


def test_log_text_reads_utf16_and_plain() -> None:
    assert ltspice.log_text("Circuit: x\n".encode("utf-16-le")) == "Circuit: x\n"
    assert ltspice.log_text(b"Circuit: x\n") == "Circuit: x\n"


def test_log_errors_ignores_steps_ltspice_recovers_from() -> None:
    text = "\n".join(
        [
            "Direct Newton iteration failed to find .op point.",
            "Gmin stepping succeeded in finding the operating point.",
        ]
    )
    assert ltspice.log_errors(text) == []
    assert ltspice.log_errors("Fatal Error: Could not open library file") != []
    assert ltspice.log_errors("Analysis: Time step too small") != []


def test_fixture_log_has_no_errors() -> None:
    assert ltspice.log_errors(ltspice.log_text((FIXTURES / "step.log").read_bytes())) == []


def test_read_raw_gives_each_step() -> None:
    # step.cir: x1 = ref + table(n, 0.1, -0.2, 0.3), stepped .op
    (traces,) = ltspice.read_raw(FIXTURES / "step.raw")
    x = traces["V(x1)"] - traces["V(ref)"]
    np.testing.assert_allclose(x, [0.1, -0.2, 0.3], atol=1e-9)
    np.testing.assert_allclose(traces["V(vcc)"], 5.0)


def test_setup_needs_both_settings(tmp_path: Path) -> None:
    with pytest.raises(ltspice.LtspiceError, match="LTSPICE_EXE"):
        ltspice.setup({})
    exe = tmp_path / "LTspice"
    exe.write_text("")
    with pytest.raises(ltspice.LtspiceError, match="sub/"):
        ltspice.setup({"LTSPICE_EXE": str(exe), "LTSPICE_LIB": str(tmp_path)})
    (tmp_path / "sub").mkdir()
    (tmp_path / "cmp").mkdir()
    found = ltspice.setup({"LTSPICE_EXE": str(exe), "LTSPICE_LIB": str(tmp_path)})
    assert found.lib == tmp_path


def test_lib_link_points_at_ltspice_lib(tmp_path: Path) -> None:
    lib = tmp_path / "lib_dir"
    lib.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    found = ltspice.Setup(tmp_path / "LTspice", lib)
    ltspice.link_lib(found, run)
    ltspice.link_lib(found, run)  # idempotent
    assert (run / spice.LIB_LINK).resolve() == lib.resolve()


@pytest.mark.ltspice
def test_ltspice_follower_offset_and_sharp_kink(tmp_path: Path) -> None:
    """With LTspice: Vos sets the follower offset, and a rectifier kinks sharply."""
    found = ltspice.setup()
    net = spice.Netlist("follower")
    spice.supply(net, 5.0)
    net.op_amp("dut", spice.REF_NODE, "dut_n", "dut_o", 3.32e-3)
    net.resistor("dut_rf", "dut_o", "dut_n", 10e3)
    net.directives.append(".op")
    (tr,) = ltspice.run(found, net.text(), tmp_path, "follower")
    # Q6 sign: (-) sits at (+) + Vos, so the follower output is ref + Vos
    assert tr["V(dut_o)"][0] - tr["V(ref)"][0] == pytest.approx(3.32e-3, abs=1e-6)

    net = spice.Netlist("kink")
    spice.supply(net, 5.0)
    spice.input_row(net, "x1", "V(sw)")
    net.voltage("sw", "sw", "0")
    spice.hidden_neuron(net, "B.h1", "h1", 10e3, [("B.h1.x1", "x1", 10e3)], 0.0)
    net.directives.append(".dc Vsw -0.5 0.5 1m")
    (tr,) = ltspice.run(found, net.text(), tmp_path, "kink")
    x, h = tr["V(x1)"] - tr["V(ref)"], tr["V(h1)"] - tr["V(ref)"]
    assert np.max(np.abs(h - np.maximum(-x, 0.0))) < 0.5e-3
