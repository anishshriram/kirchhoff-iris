"""S4 circuits: the L1 slice's sign convention and loads, the BENCH netlist, Vos trim."""

import numpy as np
import pytest

from kiris import paths, spice, weights_file
from kiris import positions as pos
from kiris.experiments import s4_cases
from kiris.experiments.bench_model import BenchModel, Part


def elements(net: spice.Netlist) -> dict[str, list[str]]:
    """Each element's name -> its node and value fields."""
    return {line.split()[0]: line.split()[1:] for line in net.elements}


@pytest.fixture(scope="module")
def l1_positions() -> tuple[pos.Position, ...]:
    model = weights_file.load(paths.WEIGHTS_JSON)
    return pos.build(model.network, model.masks)


def test_l1_slice_follows_the_sign_convention(l1_positions: tuple[pos.Position, ...]) -> None:
    model = weights_file.load(paths.WEIGHTS_JSON)
    net = s4_cases.l1_netlist(l1_positions, ("h2",), ("x1bar", "x2bar"), ["0"] * 4, "t")
    e = elements(net)
    w = model.network.w1[1]
    for i, row in enumerate(("x1", "x2", "x3", "x4")):
        if w[i] == 0:
            continue
        # Q6: w > 0 on the inverted row, w < 0 on the normal row, R = 10k / |w|
        line = f"{row}bar" if w[i] > 0 else row
        fields = e[f"Rl1_h2_{line}"]
        assert fields[:2] == [line, "l1_h2_n"]
        assert float(fields[2]) == pytest.approx(10e3 / abs(w[i]))


def test_l1_slice_loads_end_at_ref(l1_positions: tuple[pos.Position, ...]) -> None:
    net = s4_cases.l1_netlist(l1_positions, ("h2",), ("x1bar", "x2bar"), ["0"] * 4, "t")
    e = elements(net)
    # DR-12: the h2-bar inverter's Ra and L2.y2.h2 load h2; L1.h4.x1bar loads x1-bar
    assert e["Rl2_h2bar_ra"][:2] == ["h2", "ref"]
    assert e["Rl2_y2_h2"][:2] == ["h2", "ref"]
    assert e["Rl1_h4_x1bar"][:2] == ["x1bar", "ref"]
    assert "Xl1_h4" not in e and "Rl1_h4_rf" not in e


def test_l1_slice_needs_its_inverters(l1_positions: tuple[pos.Position, ...]) -> None:
    with pytest.raises(ValueError, match="inverters"):
        s4_cases.l1_netlist(l1_positions, ("h2",), ("x1bar",), ["0"] * 4, "t")


def test_bias_lines_go_to_gnd_and_5v() -> None:
    parts = (
        pos.Position("L1.h1.rf", "L1", "h1", "rf", pos.Role.FEEDBACK, "h1", 10e3),
        pos.Position("L1.h1.bias", "L1", "h1", "bias", pos.Role.BIAS, pos.GND, 50e3),
        pos.Position("L1.h2.rf", "L1", "h2", "rf", pos.Role.FEEDBACK, "h2", 10e3),
        pos.Position("L1.h2.bias", "L1", "h2", "bias", pos.Role.BIAS, pos.FIVE_V, 50e3),
    )
    e = elements(s4_cases.l1_netlist(parts, ("h1", "h2"), (), ["0"] * 4, "t"))
    assert e["Rl1_h1_bias"][:2] == ["0", "l1_h1_n"]  # Q6: b > 0 to GND
    assert e["Rl1_h2_bias"][:2] == ["vcc", "l1_h2_n"]  # Q6: b < 0 to 5V


def test_bench_netlist_uses_measured_ratios_and_trimmed_vos() -> None:
    def part(pid: str, ratio: float) -> Part:
        return Part(pid, "run", ratio, 0.0)

    model = BenchModel(
        rf=part("BENCH.h1.rf", 1.00572),
        weights=(
            part("BENCH.h1.x1", 0.99947),
            part("BENCH.h1.x2", 1.00348),
            part("BENCH.h1.x3", 1.00445),
        ),
        vos=3.32e-3,
        vos_run="C1",
    )
    case = s4_cases.bench_netlist(model, ["V(sw)", "0.1", "-0.1"], 3.5e-3)
    e = elements(case.net)
    assert float(e["Rbench_h1_rf"][2]) == pytest.approx(10057.2)
    assert float(e["Rbench_h1_x2"][2]) == pytest.approx(10034.8)
    assert e["Rbench_h1_x1"][:2] == ["x1", "bench_h1_n"]
    assert "Vos=0.0035" in " ".join(e["Xbench_h1"])
    with pytest.raises(ValueError):
        s4_cases.bench_netlist(model, ["0", "0"], 0.0)


def test_vos_trim_cancels_the_models_own_offset() -> None:
    assert s4_cases.trimmed_vos(3.32e-3, -0.4e-3) == pytest.approx(3.72e-3)
    assert s4_cases.trimmed_vos(3.32e-3, 0.0) == pytest.approx(3.32e-3)


def test_pwl_and_step_table() -> None:
    assert s4_cases.pwl([0, 1e-3], [0.1, 0.2]) == "PWL(0 0.1 0.001 0.2)"
    with pytest.raises(ValueError):
        s4_cases.pwl([0, 0], [1, 2])
    with pytest.raises(ValueError):
        s4_cases.pwl([0], [1, 2])
    assert s4_cases.step_table(np.array([0.5, -0.25])) == "table(n,1,0.5,2,-0.25)"
