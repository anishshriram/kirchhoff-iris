"""Demo mode's flower table (Q13, roadmap 9.1, DR-29)."""

import numpy as np
import pytest

from kiris import calibration, channels, data, paths, weights_file
from kiris.convert import calibrated_volts, volts_to_dac_codes
from kiris.demo_table import HEADER, build, offset_uv, pv_per_code, to_header

TABLE = build()
SKETCH = paths.REPO_ROOT / "firmware" / "kirchhoff_iris" / "kirchhoff_iris.ino"


def test_header_is_current() -> None:
    assert HEADER.read_text() == to_header(TABLE), "run make demo-table"


def test_flowers_use_the_main_runs_scaling() -> None:
    model = weights_file.load(paths.WEIGHTS_JSON)
    iris = data.load()
    expected = volts_to_dac_codes(data.scale(iris.features, model.scaling))
    assert np.array_equal(TABLE.codes, expected)
    assert TABLE.codes.shape == (150, 4) and TABLE.codes.min() >= 0 and TABLE.codes.max() <= 4095
    assert np.bincount(TABLE.species).tolist() == [50, 50, 50]


def test_slots_pick_y1_to_y3_from_a_meas_line() -> None:
    layout = channels.DIFF4
    node = np.arange(layout.width)
    wire = channels.node_to_wire(node, layout)
    assert [int(wire[s]) for s in TABLE.wire_slots] == [layout.index(n) for n in ("y1", "y2", "y3")]


def test_constants_reproduce_the_pc_conversion() -> None:
    cal = calibration.load_c0(paths.DATA_DIR / "calibration" / "C0" / TABLE.calibration_file)
    codes = np.zeros((1, channels.DIFF4.width), dtype=np.int64)
    for k, name in enumerate(("y1", "y2", "y3")):
        codes[0, channels.DIFF4.index(name)] = 8000 + 1000 * k
    volts = calibrated_volts(codes, cal)[0]
    for k, name in enumerate(("y1", "y2", "y3")):
        code = 8000 + 1000 * k
        uno_uv = (
            code * pv_per_code(TABLE)[k] // 1_000_000 + offset_uv(TABLE)[k]
        )  # as the Uno does it
        assert abs(uno_uv * 1e-6 - volts[channels.DIFF4.index(name)]) < 2e-6


def test_refuses_a_single_ended_calibration() -> None:
    with pytest.raises(ValueError, match="diff4"):
        build(paths.DATA_DIR / "calibration" / "C0" / "C0_2026-12-11T22-25.json")


def test_firmware_handles_demo_and_documents_it() -> None:
    text = SKETCH.read_text()
    assert 'strcmp(name, "DEMO")' in text and "//   DEMO" in text
    assert "demoRequestedAtBoot()" in text
