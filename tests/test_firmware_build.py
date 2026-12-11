"""The DR-10 warning filter and the arduino-cli commands for make firmware / make upload."""

from pathlib import Path

import pytest

from kiris import firmware_build as fb

CORE = "/Users/x/Library/Arduino15/packages/arduino/hardware/avr/1.8.8/cores/arduino/new.cpp"
SKETCH = fb.SKETCH_DIR


def test_core_warning_is_ignored() -> None:
    out = f"{CORE}:59:60: warning: unused parameter 'tag' [-Wunused-parameter]\n"
    assert fb.project_warnings(out) == []


def test_project_warnings_are_caught() -> None:
    ino = f"{SKETCH}/kirchhoff_iris.ino:222:7: warning: unused variable 'b' [-Wunused-variable]"
    cpp = f"{SKETCH}/io.cpp:111:7: warning: unused variable 'a' [-Wunused-variable]"
    out = "\n".join([f"{CORE}:59:60: warning: unused parameter 'tag'", ino, cpp, "Sketch uses"])
    assert fb.project_warnings(out) == [ino, cpp]


def test_library_warning_and_notes_are_ignored() -> None:
    lib = "/Users/x/Documents/Arduino/libraries/U8g2/src/clib/u8g2_font.c:12:3: warning: x"
    note = f"{SKETCH}/io.cpp:5:1: note: in expansion of macro"
    error_free = f"{SKETCH}/io.cpp: In function 'bool ioBegin()':"
    assert fb.project_warnings("\n".join([lib, note, error_free])) == []


def test_warning_without_column() -> None:
    line = f'{SKETCH}/config.h:9: warning: "FW_GIT" redefined'
    assert fb.project_warnings(line) == [line]


def test_other_root(tmp_path: Path) -> None:
    line = f"{tmp_path}/sketch/a.ino:1:1: warning: x"
    assert fb.project_warnings(line, tmp_path) == [line]
    assert fb.project_warnings(line, tmp_path / "elsewhere") == []


def test_firmware_version() -> None:
    sha = "0d8cb01" + "a" * 33
    assert fb.firmware_version(sha, dirty=False) == sha
    assert fb.firmware_version(sha, dirty=True) == f"{sha}-dirty"
    for bad in ("", "xyz1234", 'abc1234" -DEVIL', "abc"):
        with pytest.raises(ValueError):
            fb.firmware_version(bad, dirty=False)


def test_compile_command() -> None:
    cmd = fb.compile_command(Path("/cli"), "abc1234", Path("/b"))
    assert cmd[:2] == ["/cli", "compile"]
    assert cmd[cmd.index("--fqbn") + 1] == "arduino:avr:uno"
    assert cmd[cmd.index("--warnings") + 1] == "all"  # DR-10
    assert "--clean" in cmd  # cached objects would hide their warnings
    assert 'compiler.cpp.extra_flags=-DFW_GIT="abc1234"' in cmd  # DR-16
    assert cmd[-1] == str(fb.SKETCH_DIR)


def test_upload_needs_a_port() -> None:
    with pytest.raises(ValueError):
        fb.upload_command(Path("/cli"), "")
    cmd = fb.upload_command(Path("/cli"), "/dev/cu.usbmodem1", Path("/b"))
    assert cmd[cmd.index("--port") + 1] == "/dev/cu.usbmodem1"
    assert cmd[cmd.index("--input-dir") + 1] == "/b"


def test_upload_without_port_never_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIRIS_PORT", raising=False)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("arduino-cli must not run without a port")

    monkeypatch.setattr(fb.subprocess, "run", refuse)
    assert fb.upload(None) == 2


def test_cli_path() -> None:
    assert fb.cli_path({}) == fb.BUNDLED_CLI
    assert fb.cli_path({"ARDUINO_CLI": " "}) == fb.BUNDLED_CLI
    assert fb.cli_path({"ARDUINO_CLI": "/opt/arduino-cli"}) == Path("/opt/arduino-cli")


class _Done:
    def __init__(self, returncode: int, stdout: str) -> None:
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


def _fake_compiler(monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str) -> None:
    monkeypatch.setattr(fb, "_git", lambda *args: "" if args[0] == "status" else "abc1234")
    monkeypatch.setattr(fb.subprocess, "run", lambda *a, **k: _Done(returncode, stdout))


def test_build_fails_on_project_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    out = f"{CORE}:59:60: warning: core\n{SKETCH}/io.cpp:3:1: warning: ours\nSketch uses 1 byte"
    _fake_compiler(monkeypatch, 0, out)
    assert fb.build() == 1


def test_build_passes_with_only_core_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_compiler(monkeypatch, 0, f"{CORE}:59:60: warning: core\nSketch uses 1 byte")
    assert fb.build() == 0


def test_build_reports_compile_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_compiler(monkeypatch, 1, f"{SKETCH}/io.cpp:3:1: error: oops")
    assert fb.build() == 1


def test_upload_rebuilds_first_and_stops_on_a_failed_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def run(*args: object, **kwargs: object) -> None:
        raise AssertionError("arduino-cli upload must not run after a failed build")

    monkeypatch.setattr(fb, "build", lambda: calls.append("build") or 1)
    monkeypatch.setattr(fb.subprocess, "run", run)
    assert fb.upload("/dev/cu.usbmodem1") == 1
    assert calls == ["build"]


def test_upload_runs_after_a_clean_build(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []

    class Done:
        returncode = 0

    def run(command: list[str], check: bool) -> Done:
        order.append(command[1])
        return Done()

    monkeypatch.setattr(fb, "build", lambda: order.append("build") or 0)
    monkeypatch.setattr(fb.subprocess, "run", run)
    assert fb.upload("/dev/cu.usbmodem1") == 0
    assert order == ["build", "upload"]
