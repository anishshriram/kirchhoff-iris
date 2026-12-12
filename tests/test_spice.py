"""Netlist primitives for S4: Q6 wiring of each stage, part values, includes."""

import pytest

from kiris import spice


def elements(net: spice.Netlist) -> dict[str, list[str]]:
    """Each element's name -> its node and value fields."""
    return {line.split()[0]: line.split()[1:] for line in net.elements}


def test_node_names_are_spice_safe() -> None:
    assert spice.node("L1.h2_n") == "l1_h2_n"
    assert spice.node("0") == spice.GROUND
    with pytest.raises(ValueError):
        spice.node("1x")
    with pytest.raises(ValueError):
        spice.node("h 2")


def test_elements_are_unique_and_positive() -> None:
    net = spice.Netlist("t")
    net.resistor("a", "x", "y", 1e3)
    with pytest.raises(ValueError, match="already"):
        net.resistor("a", "x", "y", 1e3)
    with pytest.raises(ValueError):
        net.resistor("b", "x", "y", 0.0)


def test_hidden_neuron_follows_q6() -> None:
    net = spice.Netlist("t")
    spice.hidden_neuron(net, "L1.h2", "h2", 10e3, [("L1.h2.x3", "x3", 14516.0)], 3e-3)
    e = elements(net)
    assert e["Xl1_h2"][:5] == ["ref", "l1_h2_n", spice.SUPPLY_NODE, "0", "l1_h2_o"]  # (+) on ref
    assert "Vos=0.003" in " ".join(e["Xl1_h2"])
    assert e["Dl1_h2_d1"] == ["l1_h2_n", "l1_h2_o", "1N4148"]  # D1: anode (-), cathode out
    assert e["Dl1_h2_d2"] == ["l1_h2_o", "h2", "1N4148"]  # D2: anode out, cathode h
    assert e["Rl1_h2_rf"] == ["h2", "l1_h2_n", "10000"]  # Rf from h to (-)
    assert e["Rl1_h2_x3"] == ["x3", "l1_h2_n", "14516"]  # weights into (-)


def test_inverter_and_supply() -> None:
    net = spice.Netlist("t")
    spice.supply(net, 5.0)
    out = spice.inverter(net, "L1.x2bar", "x2", 10e3, 10e3, 0.0)
    e = elements(net)
    assert out == "x2bar"
    assert e["Rl1_x2bar_ra"][:2] == ["x2", "l1_x2bar_n"]
    assert e["Rl1_x2bar_rb"][:2] == ["x2bar", "l1_x2bar_n"]
    assert e["Xref"][:5] == ["div", "ref", "vcc", "0", "ref"]  # ref follower of the divider
    assert e["Cdiv"] == ["div", "0", "1e-05"]


def test_netlist_text_has_libraries_options_and_end() -> None:
    net = spice.Netlist("title")
    net.directives.append(".op")
    text = net.text().splitlines()
    assert text[0] == "* title"
    assert '.lib "lib/sub/UniversalOpAmp2.lib"' in text
    assert '.lib "lib/cmp/standard.dio"' in text
    assert any("numdgt=15" in line for line in text)
    assert text[-2:] == [".op", ".end"]


def test_input_rows_are_driven_from_ref() -> None:
    net = spice.Netlist("t")
    spice.input_row(net, "x1", "0.25")
    assert net.elements == ["Bin_x1 x1 0 V=V(ref)+(0.25)"]
