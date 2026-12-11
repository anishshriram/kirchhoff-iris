"""Compile and upload the Uno firmware, with the zero-warning rule for project sources.

Decision DR-10: firmware compiles with all warnings enabled, and the build fails
only on a warning that points to a file under `firmware/`. The Arduino core and
the libraries are exempt. DR-16: the build embeds the git hash (`-dirty` if
`firmware/` has uncommitted changes), which the firmware reports with `VER`.

`python -m kiris.firmware_build compile` is `make firmware`. `upload` is
`make upload`: it needs an explicit port (`KIRIS_PORT` or `--port`), because
uploading touches the real hardware (AGENTS.md stop-and-ask, item 1).
"""

import argparse
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from kiris import config, paths

FQBN = "arduino:avr:uno"  # Elegoo Uno R3 (AGENTS.md Stack)
FIRMWARE_ROOT: Path = paths.REPO_ROOT / "firmware"
SKETCH_DIR: Path = FIRMWARE_ROOT / "kirchhoff_iris"
BUILD_DIR: Path = paths.REPO_ROOT / "build" / "firmware"
BUNDLED_CLI = Path(
    "/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli"
)

_WARNING = re.compile(r"^(?P<path>[^\n]+?):\d+(?::\d+)?: warning: ", re.MULTILINE)
_VERSION = re.compile(r"^[0-9a-f]{7,40}(-dirty)?$")


def project_warnings(output: str, firmware_root: Path = FIRMWARE_ROOT) -> list[str]:
    """The compiler warning lines whose file lies under `firmware_root` (DR-10)."""
    root = firmware_root.resolve()
    found: list[str] = []
    for match in _WARNING.finditer(output):
        if Path(match.group("path")).resolve().is_relative_to(root):
            line_end = output.find("\n", match.start())
            found.append(output[match.start() : None if line_end < 0 else line_end])
    return found


def firmware_version(git_hash: str, dirty: bool) -> str:
    """The version string embedded as FW_GIT: the commit hash, plus `-dirty` (DR-16)."""
    version = f"{git_hash}-dirty" if dirty else git_hash
    if not _VERSION.match(version):
        raise ValueError(f"not a git hash: {git_hash!r}")
    return version


def cli_path(environ: Mapping[str, str] | None = None) -> Path:
    """arduino-cli from `ARDUINO_CLI`, else the copy bundled with Arduino IDE 2."""
    configured = config.arduino_cli(environ)
    return Path(configured) if configured else BUNDLED_CLI


def compile_command(
    cli: Path, version: str, build_dir: Path = BUILD_DIR, sketch_dir: Path = SKETCH_DIR
) -> list[str]:
    """arduino-cli arguments for a clean build with every warning enabled (DR-10)."""
    return [
        str(cli),
        "compile",
        "--fqbn",
        FQBN,
        "--warnings",
        "all",
        "--clean",  # cached objects would hide their warnings
        "--build-path",
        str(build_dir),
        "--build-property",
        f'compiler.cpp.extra_flags=-DFW_GIT="{version}"',
        str(sketch_dir),
    ]


def upload_command(cli: Path, port: str, build_dir: Path = BUILD_DIR) -> list[str]:
    """arduino-cli arguments to upload the last build to `port` (owner only)."""
    if not port:
        raise ValueError("upload needs an explicit port (KIRIS_PORT or --port)")
    return [str(cli), "upload", "--fqbn", FQBN, "--port", port, "--input-dir", str(build_dir)]


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, cwd=paths.REPO_ROOT, check=True
    )
    return result.stdout.strip()


def build(sketch_dir: Path = SKETCH_DIR, firmware_root: Path = FIRMWARE_ROOT) -> int:
    """Compile the firmware; return a process exit code (non-zero on any project warning)."""
    dirty = bool(_git("status", "--porcelain", "--", "firmware"))
    version = firmware_version(_git("rev-parse", "HEAD"), dirty)
    command = compile_command(cli_path(), version, BUILD_DIR, sketch_dir)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    print(output)
    if result.returncode != 0:
        print(f"firmware: compile failed (exit {result.returncode})", file=sys.stderr)
        return result.returncode
    warnings = project_warnings(output, firmware_root)
    if warnings:
        print(f"firmware: {len(warnings)} warning(s) in firmware/ (DR-10):", file=sys.stderr)
        for line in warnings:
            print(f"  {line}", file=sys.stderr)
        return 1
    print(f"firmware: built {version}, no warnings in firmware/ (DR-10)")
    return 0


def upload(port: str | None) -> int:
    """Compile afresh, then upload. Stop and ask first: this touches the real Uno.

    Rebuilding first means the Uno never gets a stale build from an older commit,
    and a build with a project warning (DR-10) is never uploaded.
    """
    chosen = port or config.serial_port()
    try:
        command = upload_command(cli_path(), chosen or "")
    except ValueError as err:
        print(f"upload: {err}", file=sys.stderr)
        return 2
    built = build()
    if built != 0:
        print("upload: not uploading, the build failed", file=sys.stderr)
        return built
    return subprocess.run(command, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for `make firmware` and `make upload`."""
    parser = argparse.ArgumentParser(description="Build or upload the Uno firmware")
    parser.add_argument("action", choices=["compile", "upload"])
    parser.add_argument("--port", help="serial port for upload (else KIRIS_PORT)")
    args = parser.parse_args(argv)
    config.load_env()
    return build() if args.action == "compile" else upload(args.port)


if __name__ == "__main__":
    sys.exit(main())
