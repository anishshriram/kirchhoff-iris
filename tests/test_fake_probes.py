"""Fake bench probes: L1 nodes on borrowed ADC columns (C2 x-bar, DR-32 (-) node, output)."""

from dataclasses import replace

import numpy as np
import pytest

from kiris import circuit, paths, weights_file
from kiris import positions as pos
from kiris.fake_bench import probe_volts
from kiris.fake_firmware import FakeBench

LOADED = weights_file.load(paths.WEIGHTS_JSON)
POSITIONS = pos.on_boards(pos.build(LOADED.network, LOADED.masks), ("L1",))
PARAMS = replace(
    circuit.ideal_params(POSITIONS), vos={**dict.fromkeys(pos.OPAMPS, 0.0), "L1.h2": 2e-3}
)


def test_probes_read_minus_out_and_xbar() -> None:
    on = circuit.simulate(POSITIONS, PARAMS, np.array([[0.0, 0.0, 0.0, -0.5]]))
    off = circuit.simulate(POSITIONS, PARAMS, np.array([[0.0, 0.0, 0.0, 0.5]]))
    assert probe_volts("h2.minus", on, PARAMS) == pytest.approx(2e-3)
    assert probe_volts("h2.out", on, PARAMS) > on.h[0, 1]
    assert probe_volts("h2.out", off, PARAMS) == pytest.approx(2e-3 - 0.55)
    assert probe_volts("x4bar", on, PARAMS) == pytest.approx(0.5)


def test_probes_need_free_columns() -> None:
    with pytest.raises(ValueError, match="jig"):
        FakeBench(boards=frozenset({"IO", "L1", "JIG"}), adc="diff4", probes=(("y1", "x1bar"),))
    with pytest.raises(ValueError, match="spare"):
        FakeBench(boards=frozenset({"IO", "L1"}), probes=(("spare", "h1.minus"),))
    with pytest.raises(ValueError, match="probe node"):
        FakeBench(boards=frozenset({"IO", "L1"}), adc="diff4", probes=(("y1", "h9.minus"),))
    with pytest.raises(ValueError, match="L1"):
        FakeBench(adc="diff4", probes=(("y1", "x1bar"),))


def test_probed_column_reaches_the_codes() -> None:
    from kiris.fake_bench import meas_volts, node_volts

    bench = FakeBench(
        boards=frozenset({"IO", "L1"}),
        adc="diff4",
        probes=(("spare", "h2.minus"),),
        params=replace(PARAMS, v_ref=2.48, v_5v=4.96),
        vcc=4.96,
    )
    nodes = node_volts(bench, lambda _c: 2.48, (POSITIONS, bench.params or PARAMS))
    signal, minus = meas_volts(bench, nodes)
    spare = bench.layout.index("spare")
    assert signal[spare] - minus[spare] == pytest.approx(2e-3)
