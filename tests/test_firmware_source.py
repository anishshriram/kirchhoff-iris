"""Source checks that guard the firmware's hard rules without hardware.

AGENTS.md hard rules 4 (no math on the Uno) and 6 (never D0/D1, OLED never
during conversions, fail-safe to 2048), decisions Q8 (no EEPROM writes),
Q9 (100 kHz), DR-11 (one mux-channel table) and DR-16 (3 s fail-safe).
"""

import re
from pathlib import Path

import pytest

from kiris import firmware_build as fb


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


@pytest.fixture(scope="module")
def sources() -> dict[str, str]:
    files = sorted(fb.SKETCH_DIR.glob("*.ino")) + sorted(fb.SKETCH_DIR.glob("*.[ch]*"))
    assert files, "no firmware sources found"
    return {p.name: _strip_comments(p.read_text(encoding="utf-8")) for p in files}


def _all(sources: dict[str, str]) -> str:
    return "\n".join(sources.values())


def test_one_mux_channel_table(sources: dict[str, str]) -> None:
    # DR-11: the table is defined once, with exactly these channels.
    code = _all(sources)
    assert re.findall(r"DAC_MUX_CHANNEL\[N_DACS\]\s*=\s*\{([^}]*)\}", code) == ["0, 1, 4, 5, 6"]
    # Only io.cpp indexes the table or talks to the mux, and only selectMux writes MUX_ADDR.
    for name, text in sources.items():
        if name not in ("io.cpp", "config.h"):
            assert "MUX_ADDR" not in text, name
    io = sources["io.cpp"]
    assert io.count("beginTransmission(MUX_ADDR)") == 1
    select = io[io.index("bool selectMux(") :]
    assert "beginTransmission(MUX_ADDR)" in select[: select.index("\n}\n")]


def test_no_eeprom_write(sources: dict[str, str]) -> None:
    # Q8: routine DAC updates never write EEPROM; Q9: every write stays at I2C_HZ.
    calls = re.findall(r"setVoltage\(([^)]*)\)", _all(sources))
    assert calls, "no DAC writes found"
    for args in calls:
        parts = [a.strip() for a in args.split(",")]
        assert parts[1:] == ["false", "I2C_HZ"], args
    assert "EEPROM" not in _all(sources)


def test_serial_pins_unused(sources: dict[str, str]) -> None:
    # Hard rule 6: D0/D1 are the USB serial port.
    code = _all(sources)
    assert not re.search(r"(pinMode|digitalWrite|digitalRead)\(\s*[01]\s*[,)]", code)
    assert re.search(r"ADS_RDY_PIN\[N_ADS\]\s*=\s*\{2, 3, 4, 6\}", code)  # Q10, DR-29
    assert "INPUT_PULLUP" in sources["io.cpp"]


def test_failsafe_returns_to_mid_scale(sources: dict[str, str]) -> None:
    code = _all(sources)
    assert re.search(r"DAC_MID\s*=\s*2048\b", code)
    assert re.search(r"FAILSAFE_MS\s*=\s*3000\b", code)  # DR-16
    loop = sources["kirchhoff_iris.ino"].split("void loop()")[1]
    assert "setAllDacsMid()" in loop


def test_bus_speed_and_adc_settings(sources: dict[str, str]) -> None:
    code = _all(sources)
    assert re.search(r"I2C_HZ\s*=\s*100000UL", code)  # Q9
    assert "setBusClock(I2C_HZ)" in code  # U8g2 would otherwise switch to 400 kHz
    io = sources["io.cpp"]
    for field in ("ADS_PGA_4V096 = 0x0200", "ADS_MODE_SINGLE = 0x0100", "ADS_DR_128SPS = 0x0080"):
        assert field in io  # Q10: GAIN_ONE, single shot, 128 SPS


def test_no_math_on_measurements(sources: dict[str, str]) -> None:
    # Hard rule 4: raw codes only, so no floating point anywhere in the firmware.
    assert not re.search(r"\b(float|double)\b", _all(sources))


def test_oled_drawn_only_at_startup(sources: dict[str, str]) -> None:
    # Hard rule 6 and DR-16: one static screen in setup(), never during conversions.
    ino = sources["kirchhoff_iris.ino"]
    assert ino.count("drawStartupScreen()") == 2  # definition and one call
    assert ino.index("drawStartupScreen();") > ino.index("void setup()")
    assert "oled." not in sources["io.cpp"]


def test_sketch_folder_matches_layout() -> None:
    assert Path(fb.paths.REPO_ROOT) / "firmware" / "kirchhoff_iris" == fb.SKETCH_DIR
    assert (fb.SKETCH_DIR / "kirchhoff_iris.ino").is_file()


def test_ready_pin_timeouts_are_counted(sources: dict[str, str]) -> None:
    # E1a (2026-12-11): a dead RDY pin ran every wait to the timeout, but the OS bit
    # was set by then, so slow stayed 0. A pin that never fell must count as slow.
    io = sources["io.cpp"]
    body = io[io.index("bool waitAndRead(") : io.index("bool ioBegin(")]
    assert "lowSeen[c] = true" in body
    assert re.search(r"bool counted = !lowSeen\[c\];\s*if \(counted\) \{\s*slowRdy\+\+;", body)


def test_round_line_is_sent_before_the_next_round(sources: dict[str, str]) -> None:
    # C0 (2026-12-11): serial sending during slot 0 dipped the 5 V; A0 read 0.08% low.
    ino = sources["kirchhoff_iris.ino"]
    body = ino[ino.index("void printCodes(") : ino.index("void commandMeasure(")]
    assert re.search(r"Serial\.println\(\);\s*Serial\.flush\(\);\s*\}\s*$", body)


def test_four_chips_read_against_ref(sources: dict[str, str]) -> None:
    # DR-29: ADS #4 at 0x4B; slots 0-2 differential against A3, slot 3 A3 alone.
    config, io, ino = sources["config.h"], sources["io.cpp"], sources["kirchhoff_iris.ino"]
    assert re.search(r"ADS_ADDR\[N_ADS\] = \{0x48, 0x49, 0x4A, 0x4B\}", config)
    assert "const uint8_t N_ADS = 4;" in config
    # ADS1115 MUX field: AIN0-AIN3, AIN1-AIN3, AIN2-AIN3, then AIN3 alone (datasheet 8.6.3).
    assert "ADS_MUX_SLOT[N_ADS_CHANNELS] = {0x1000, 0x2000, 0x3000, 0x7000}" in io
    assert "ADS_MUX_JIG[N_JIG_CHANNELS] = {0x4000, 0x5000, 0x6000}" in io  # Q7: single-ended
    assert "printCodes('D', codes, N_MEAS_CODES);" in ino
    assert 'F(" adc=diff4")' in ino
