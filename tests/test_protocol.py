"""Serial protocol parsing and command formatting (Q13, DR-11, DR-16)."""

import pytest

from kiris import protocol as p

VER_LINE = (
    "VER kirchhoff_iris d2b806276dc9d58611438b03c780d631b55f5154 i2c_hz=100000 gain=1 "
    "sps=128 settle_ms=5 failsafe_ms=3000 dac_mux=0,1,4,5,6"
)


def test_measurement_rounds() -> None:
    line = "D 15433 21825 12984 12565 19837 30924 19847 31130 30578 9398 -13 19840"
    reply = p.parse_line(line)
    assert reply == p.Round(
        "D", (15433, 21825, 12984, 12565, 19837, 30924, 19847, 31130, 30578, 9398, -13, 19840)
    )
    assert p.parse_line("J 24220 12100 -13") == p.Round("J", (24220, 12100, -13))


@pytest.mark.parametrize(
    "line",
    [
        "D 1 2 3",  # too few codes
        "J 1 2 3 4",  # too many
        "J 1 x 3",  # not a number
        "J 1 2 40000",  # outside int16
        "END MEAS 0 0",  # zero rounds
        "END FOO 1 0",
        "READY other_sketch abc1234",
        "VER kirchhoff_iris nothex",
        "OK",
        "",
        "\x00\xff garbled",
    ],
)
def test_malformed_lines_are_unknown(line: str) -> None:
    assert isinstance(p.parse_line(line), p.Unknown)


def test_control_replies() -> None:
    assert p.parse_line("END MEAS 5 0") == p.End("MEAS", 5, 0)
    assert p.parse_line("END JIG 50 2\r") == p.End("JIG", 50, 2)
    assert p.parse_line("OK SET") == p.Ok("SET")
    assert p.parse_line("ERR ADC read failed") == p.Error("ADC read failed")
    assert p.parse_line("FAILSAFE") == p.Failsafe(ok=True)
    assert p.parse_line("FAILSAFE ERR DAC write failed") == p.Failsafe(ok=False)
    assert p.parse_line("READY kirchhoff_iris d2b8062") == p.Ready("d2b8062")
    assert p.parse_line("READY kirchhoff_iris unknown") == p.Ready("unknown")


def test_version_settings() -> None:
    reply = p.parse_line(VER_LINE)
    assert isinstance(reply, p.Version)
    assert reply.git.startswith("d2b8062")
    assert reply.settings["dac_mux"] == "0,1,4,5,6"  # DR-11
    assert reply.settings["failsafe_ms"] == "3000"  # DR-16
    assert reply.line == VER_LINE


def test_commands() -> None:
    assert p.set_command((0, 2048, 4095, 1)) == "SET 0 2048 4095 1"
    assert p.ch_command(6, 2500) == "CH 6 2500"
    assert p.meas_command(4) == "MEAS 4"
    assert p.jig_command(10_000) == "JIG 10000"


@pytest.mark.parametrize("channel", [2, 3, 7, 8, -1])
def test_ch_refuses_channels_without_a_dac(channel: int) -> None:
    with pytest.raises(p.ProtocolError):
        p.ch_command(channel, 2048)


def test_command_ranges() -> None:
    with pytest.raises(p.ProtocolError):
        p.set_command((0, 0, 0, 4096))
    with pytest.raises(p.ProtocolError):
        p.set_command((0, 0, 0))  # type: ignore[arg-type]  # deliberately the wrong length
    for bad in (0, 10_001):
        with pytest.raises(p.ProtocolError):
            p.meas_command(bad)
        with pytest.raises(p.ProtocolError):
            p.jig_command(bad)


def test_channel_table_matches_dr11() -> None:
    assert p.INPUT_MUX_CHANNELS == (0, 1, 4, 5)
    assert p.SPARE_MUX_CHANNEL == 6
