"""The whole-network netlist (S5): every position once, Q6 nodes, ref, and model parameters."""

import numpy as np
import pytest

from kiris import circuit, network, paths, placement, spice, weights_file
from kiris import positions as pos
from kiris.experiments import s5
from kiris.netlist import IDEAL_DIODE, Parts, Values, full_netlist, line_node, model_params


def elements(net: spice.Netlist) -> dict[str, list[str]]:
    """Each element's name -> its node and value fields."""
    return {line.split()[0]: line.split()[1:] for line in net.elements}


Built = tuple[tuple[pos.Position, ...], dict[str, float]]


@pytest.fixture(scope="module")
def built() -> Built:
    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    return positions, {p.id: p.ideal_ohms for p in positions}


def inputs() -> list[str]:
    return ["0.1", "-0.2", "0.3", "-0.4"]


def test_every_position_is_one_resistor_on_its_opamp(built: Built) -> None:
    positions, ohms = built
    net = full_netlist(positions, Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0)), inputs(), "t")
    e = elements(net)
    for p in positions:
        name = "R" + spice.node(p.id)
        assert name in e, p.id
        a, b, value = e[name]
        assert float(value) == pytest.approx(ohms[p.id])
        minus = spice.minus_node(p.opamp)
        if p.role == pos.Role.FEEDBACK:  # Q6: Rf (Rb) from the stage's output to its (-)
            assert (a, b) == (spice.node(p.opamp.split(".")[1]), minus)
        else:  # Q6: every other resistor from its source line into (-)
            assert (a, b) == (line_node(p.source), minus)
    stage_resistors = [k for k in e if k.startswith("R") and not k.startswith("Rdiv")]
    assert len(stage_resistors) == len(positions)
    assert sum(k.startswith("X") for k in e) == len(pos.OPAMPS) + 1  # the 15 halves + ref buffer


def test_bias_lines_end_on_gnd_and_5v() -> None:
    assert line_node(pos.GND) == spice.GROUND
    assert line_node(pos.FIVE_V) == spice.SUPPLY_NODE
    assert line_node("x1bar") == "x1bar"


def test_output_neuron_has_no_diode(built: Built) -> None:
    positions, ohms = built
    net = full_netlist(positions, Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0)), inputs(), "t")
    e = elements(net)
    for y in network.OUTPUT_NAMES:
        assert e["Xl2_" + y][:5] == ["ref", f"l2_{y}_n", spice.SUPPLY_NODE, "0", y]
    assert sum(k.startswith("D") for k in e) == 2 * network.N_HIDDEN  # D1, D2 per neuron only


def test_vos_and_divider_reach_the_netlist(built: Built) -> None:
    positions, ohms = built
    vos = {o: 1e-3 * i for i, o in enumerate(pos.OPAMPS)}
    values = Values(ohms, vos, ref_vos=-2e-3, div_top=9_980.0, div_bot=10_010.0, v5=4.98)
    e = elements(full_netlist(positions, values, inputs(), "t"))
    assert e["Rdiv_top"] == [spice.SUPPLY_NODE, spice.DIVIDER_NODE, "9980"]
    assert e["Rdiv_bot"] == [spice.DIVIDER_NODE, spice.GROUND, "10010"]
    assert "Vos=-0.002" in " ".join(e["Xref"])
    assert e["V5v"][-1] == "4.98"
    assert f"Vos={vos['L1.h3']:.9g}" in " ".join(e["Xl1_h3"])


def test_model_params_carry_the_same_ref(built: Built) -> None:
    _, ohms = built
    values = Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0), 1e-3, 9_000.0, 11_000.0, 5.0)
    assert values.v_ref == pytest.approx(5.0 * 11_000 / 20_000 + 1e-3)
    params = model_params(values)
    assert params.v_ref == values.v_ref
    assert params.v_5v == 5.0
    assert params.ohms == dict(ohms)


def test_ideal_parts_switch_the_models(built: Built) -> None:
    positions, ohms = built
    values = Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0))
    as_built = full_netlist(positions, values, inputs(), "t")
    ideal = full_netlist(positions, values, inputs(), "t", Parts(True, True))
    assert "Avol=398000" in as_built.text()
    assert "1N4148" in " ".join(elements(as_built)["Dl1_h1_d1"])
    assert "Avol=1e+09" in ideal.text() and "Avol=398000" not in ideal.text()
    assert elements(ideal)["Dl1_h1_d1"][-1] == IDEAL_DIODE
    assert any(d.startswith(f".model {IDEAL_DIODE}") for d in ideal.directives)


def test_missing_values_and_inputs_are_refused(built: Built) -> None:
    positions, ohms = built
    short = dict(ohms)
    short.pop(positions[0].id)
    with pytest.raises(ValueError, match="no value"):
        full_netlist(positions, Values(short, dict.fromkeys(pos.OPAMPS, 0.0)), inputs(), "t")
    with pytest.raises(ValueError, match="inputs"):
        full_netlist(positions, Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0)), ["0"] * 3, "t")


def test_s5_cases_and_runs() -> None:
    rows = placement.read(paths.PLACEMENT_CSV)
    cases = s5.cases(rows, (9_990.0, 10_005.0))
    assert [c.name for c in cases] == ["A", "B", "C"]
    a, b, c = cases
    assert a.values.v_ref == pytest.approx(2.5) and not any(a.values.vos.values())
    assert all(abs(v) <= s5.VOS_LIMIT_V for v in b.values.vos.values()) and b.values.ref_vos
    assert c.values.div_bot == 10_005.0
    measured = {r.position_id: float(r.measured_ohms) for r in rows if r.measured_ohms}
    assert all(c.values.ohms[k] == v for k, v in measured.items())
    runs = s5.runs(cases)
    gated = [r for r in runs if r.limit_mv is not None]
    assert len(gated) == 8 and len(runs) == 9  # the 88 dB run is reported, not gated
    assert len({r.name for r in runs}) == len(runs)  # one netlist file each


def test_compare_finds_the_worst_node() -> None:
    names = s5.node_names()
    model = np.zeros((3, len(names)))
    sim = model.copy()
    sim[1, names.index("y2")] = 2e-4  # 0.2 mV
    case = s5.Case("A", "t", Values({}, {}))
    run = s5.Run(case, Parts(), s5.AS_BUILT, s5.LIMIT_MV)
    result = s5.compare(run, sim, np.full(3, 2.5), model)
    assert (result.worst_node, result.worst_flower) == ("y2", 2)
    assert result.worst_mv == pytest.approx(0.2) and not result.ok
    budget = s5.compare(s5.Run(case, Parts(), "x", None), sim, np.full(3, 2.5), model)
    assert budget.ok  # budget runs are not gated


def test_model_nodes_match_circuit_simulate(built: Built) -> None:
    positions, ohms = built
    values = Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0))
    x = np.array([[0.1, -0.2, 0.3, -0.4]])
    nodes = circuit.simulate(positions, model_params(values), x)
    got = s5.model_nodes(positions, values, x)
    assert got[0, -3:] == pytest.approx(nodes.y[0])


def test_model_gets_the_netlists_gain_and_leakage(built: Built) -> None:
    _, ohms = built
    values = Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0))
    assert model_params(values).aol == float("inf")
    as_built = model_params(values, Parts())
    assert (as_built.aol, as_built.diode_leak) == (spice.OpAmpModel().avol, spice.DIODE_IS)
    ideal = model_params(values, Parts(True, True))
    assert ideal.aol == 1e9 and ideal.diode_leak == 1e-14
    assert model_params(values, Parts(avol=s5.MIN_AOL)).aol == pytest.approx(25_118.86, rel=1e-6)


def test_worst_cases_grow_with_each_term(built: Built) -> None:
    positions, ohms = built
    x = np.random.default_rng(0).uniform(-1, 1, (40, 4))
    worst = s5.worst_cases(positions, Values(ohms, dict.fromkeys(pos.OPAMPS, 0.0)), x)
    typical, gain, leak, both = worst.values()
    assert 0 < typical["y_mv"] < gain["y_mv"]
    assert leak["y_mv"] > typical["y_mv"]
    assert both["y_mv"] >= max(gain["y_mv"], leak["y_mv"]) * 0.9
