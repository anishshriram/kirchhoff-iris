"""The PC link against the fake Uno and scripted transports: fail-safe, errors, timeouts."""

from collections import deque
from collections.abc import Callable

import pytest

from kiris import instrument as inst
from kiris import protocol
from kiris.fake_firmware import FakeBench

MID = (2048, 2048, 2048, 2048)


def fake(bench: FakeBench | None = None) -> inst.FakeInstrument:
    instrument = inst.FakeInstrument(bench)
    instrument.wait_ready()
    return instrument


class Scripted:
    """A transport that answers each command with canned lines."""

    def __init__(self, start: list[str], answers: Callable[[str], list[str]]) -> None:
        self.lines: deque[str] = deque(start)
        self.answers = answers
        self.sent: list[str] = []

    def write_line(self, line: str) -> None:
        self.sent.append(line)
        self.lines.extend(self.answers(line))

    def read_line(self, timeout_s: float) -> str | None:
        return self.lines.popleft() if self.lines else None

    def close(self) -> None:
        pass


def test_open_without_a_port_is_the_fake() -> None:
    instrument = inst.open_instrument(None)
    assert instrument.is_fake
    assert instrument.ready == protocol.Ready("0000000")


def test_jig_sends_ch_then_jig_back_to_back() -> None:
    instrument = fake()
    m = instrument.jig(5, 2500)
    assert instrument.firmware.received == ["CH 6 2500", "JIG 5"]
    assert m.kind == "JIG" and len(m.rounds) == 5 and m.slow == 0
    assert m.dac[6] == 2500
    assert all(len(r) == 3 for r in m.rounds)


def test_meas_returns_every_round() -> None:
    m = fake().meas(3, (1000, 2000, 3000, 4000))
    assert len(m.rounds) == 3 and all(len(r) == 12 for r in m.rounds)
    assert [m.dac[c] for c in protocol.INPUT_MUX_CHANNELS] == [1000, 2000, 3000, 4000]


def test_failsafe_while_idle_is_harmless() -> None:
    instrument = fake()
    instrument.jig(1, 2500)
    instrument.firmware.advance(10.0)  # operator swapping the part
    m = instrument.jig(2, 2500)  # drains the FAILSAFE, then sets and measures
    assert instrument.failsafes == 1
    assert m.dac[6] == 2500 and instrument.firmware.dac[6] == 2500
    assert any(line.text == "FAILSAFE" for line in instrument.log)


def test_failsafe_between_setting_and_measuring_raises() -> None:
    instrument = fake()
    instrument.ch(6, 2500)
    instrument.firmware.advance(4.0)  # the PC stalls after OK CH
    with pytest.raises(inst.FailsafeError):
        instrument._measure("JIG", 2)
    assert instrument.dac[6] == 2048  # the tracked state follows the Uno


def test_failsafe_updates_the_tracked_dac_state() -> None:
    instrument = fake()
    instrument.set((1, 2, 3, 4))
    instrument.firmware.advance(4.0)
    instrument.ping()
    assert instrument.dac == dict.fromkeys(protocol.DAC_MUX_CHANNELS, 2048)


def test_error_mid_measurement_raises() -> None:
    instrument = fake(FakeBench(error_after_rounds=2))
    with pytest.raises(inst.FirmwareError, match="ADC read failed"):
        instrument.jig(5, 2500)


def test_version() -> None:
    version = fake().version()
    assert version.settings["dac_mux"] == "0,1,4,5,6"


def test_log_has_both_directions_with_offsets() -> None:
    instrument = fake()
    instrument.ping()
    texts = [(line.direction, line.text) for line in instrument.log]
    assert texts[:3] == [("<", "READY kirchhoff_iris 0000000"), (">", "PING"), ("<", "OK PING")]
    assert instrument.log[0].time.utcoffset() is not None
    assert " > PING" in instrument.log[1].format()


def test_noise_lines_are_logged_and_ignored() -> None:
    def answers(line: str) -> list[str]:
        return ["\x00junk", "OK PING"] if line == "PING" else []

    instrument = inst.Instrument(Scripted(["garbage", "READY kirchhoff_iris abc1234"], answers))
    instrument.wait_ready()
    instrument.ping()
    assert [line.text for line in instrument.log if line.direction == "<"][-2:] == [
        "\x00junk",
        "OK PING",
    ]


def test_silence_times_out() -> None:
    instrument = inst.Instrument(Scripted([], lambda line: []))
    with pytest.raises(inst.LinkTimeoutError):
        instrument.wait_ready(timeout_s=2.0)
    instrument.ready = protocol.Ready("abc1234")
    with pytest.raises(inst.LinkTimeoutError):
        instrument.ping()


def test_uno_restart_mid_session_raises() -> None:
    def answers(line: str) -> list[str]:
        return ["READY kirchhoff_iris abc1234"]

    instrument = inst.Instrument(Scripted(["READY kirchhoff_iris abc1234"], answers))
    instrument.wait_ready()
    with pytest.raises(inst.InstrumentError, match="restarted"):
        instrument.ping()


def test_round_count_mismatch_raises() -> None:
    def answers(line: str) -> list[str]:
        if line.startswith("CH"):
            return ["OK CH"]
        return ["J 1 2 3", "END JIG 2 0"]

    instrument = inst.Instrument(Scripted(["READY kirchhoff_iris abc1234"], answers))
    instrument.wait_ready()
    with pytest.raises(inst.InstrumentError, match="got 1 rounds"):
        instrument.jig(2, 2500)


def test_serial_transport_joins_partial_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = deque([b"OK P", b"ING\r\n", b""])

    class Port:
        timeout = 0.0

        def __init__(self, port: str, baud: int, timeout: float) -> None:
            self.written = b""

        def readline(self) -> bytes:
            return chunks.popleft()

        def write(self, data: bytes) -> None:
            self.written += data

        def flush(self) -> None:
            pass

        def fileno(self) -> int:
            return 99

        def close(self) -> None:
            pass

    locks: list[int] = []
    monkeypatch.setattr(inst.serial, "Serial", Port)
    monkeypatch.setattr(inst.fcntl, "ioctl", lambda fd, request: locks.append(request))
    transport = inst.SerialTransport("/dev/null")
    assert locks == [inst.termios.TIOCEXCL]  # exclusive: an upload can't reset a run
    assert transport.read_line(0.1) is None  # half a line so far
    assert transport.read_line(0.1) == "OK PING"
    assert transport.read_line(0.1) is None
    transport.write_line("PING")
