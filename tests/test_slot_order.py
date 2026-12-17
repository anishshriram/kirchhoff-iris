"""ORDER, the slot-order diagnostic (2026-12-17): the first conversion of every round
reads about 3 mV off. Rounds can start at another slot or throw conversions away first;
the output order never changes, and the default is today's behaviour."""

import json
import re
from pathlib import Path

import pytest

from kiris import capture, protocol
from kiris import firmware_build as fb
from kiris.instrument import FakeInstrument, FirmwareError


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def test_order_command_limits() -> None:
    assert protocol.order_command(1, 0) == "ORDER 1 0"
    assert protocol.order_command(3, 3) == "ORDER 3 3"
    for first, discard in ((4, 0), (-1, 0), (0, 4)):
        with pytest.raises(protocol.ProtocolError):
            protocol.order_command(first, discard)


def test_fake_uno_takes_order_and_reports_it() -> None:
    uno = FakeInstrument()
    uno.wait_ready()
    assert uno.version().settings["order"] == "0,0"
    uno.order(2, 1)
    assert uno.version().settings["order"] == "2,1"
    take = uno.meas(3, (2048, 2048, 2048, 2048))
    assert len(take.rounds) == 3 and all(len(r) == protocol.N_MEAS_CODES for r in take.rounds)


def test_fake_uno_refuses_a_bad_order() -> None:
    uno = FakeInstrument()
    uno.wait_ready()
    uno._send("ORDER 4 0")  # past the protocol check, as a typo on the wire would be
    with pytest.raises(FirmwareError, match="ORDER needs"):
        uno._next("OK ORDER")


def test_capture_sends_order_only_when_asked(tmp_path: Path) -> None:
    base = ["meas", "2", "--set", "1638", "2048", "2048", "2048", "--experiment", "SLOT"]
    assert capture.main([*base, "--out", str(tmp_path / "a")]) == 0
    assert capture.main([*base, "--first-slot", "1", "--out", str(tmp_path / "b")]) == 0
    (plain,) = (tmp_path / "a").iterdir()
    (rotated,) = (tmp_path / "b").iterdir()
    assert "> ORDER" not in (plain / "serial.log").read_text()
    log = (rotated / "serial.log").read_text()
    assert log.index("> ORDER 1 0") < log.index("> VER")
    meta = json.loads((rotated / "metadata.json").read_text())
    assert "order=1,0" in meta["firmware_ver"]


def test_firmware_defaults_to_the_old_order() -> None:
    ino = (fb.SKETCH_DIR / "kirchhoff_iris.ino").read_text()
    io = (fb.SKETCH_DIR / "io.cpp").read_text()
    assert "uint8_t firstSlot = 0;" in ino and "uint8_t discardCount = 0;" in ino
    assert 'strcmp(name, "ORDER")' in ino and 'F(" order=")' in ino
    body = io[io.index("bool measureRound(") : io.index("bool measureJig(")]
    assert "const uint8_t k = (firstSlot + n) % N_ADS_CHANNELS;" in body
    assert "codes[c * N_ADS_CHANNELS + k] = round[c];" in body  # output order unchanged
    assert re.search(r"for \(uint8_t i = 0; i < discard; i\+\+\)", body)
