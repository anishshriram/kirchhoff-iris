"""Round trips with the real Uno. Skipped unless `make test-hw` (owner present, KIRIS_PORT set)."""

import pytest

from kiris import config, protocol
from kiris.instrument import open_instrument

pytestmark = pytest.mark.hardware


def port() -> str:
    config.load_env()
    found = config.serial_port()
    if found is None:
        pytest.skip("KIRIS_PORT is not set")
    return found


def test_ver_and_ping() -> None:
    instrument = open_instrument(port())
    try:
        version = instrument.version()
        assert version.settings["dac_mux"] == "0,1,4,5,6"  # DR-11
        assert version.settings["i2c_hz"] == "100000"  # Q9
        instrument.ping()
    finally:
        instrument.close()


def test_meas_at_mid_scale() -> None:
    instrument = open_instrument(port())
    try:
        m = instrument.meas(2, (protocol.DAC_MID,) * 4)
        assert len(m.rounds) == 2 and all(len(r) == 12 for r in m.rounds)
    finally:
        instrument.close()
