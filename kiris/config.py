"""Local settings read from the environment and the git-ignored `.env` file.

Real hardware is used only when a serial port is given explicitly
(`KIRIS_PORT` or `--port`); otherwise every caller gets the fake instrument
(AGENTS.md, "Fake and real hardware"). The LTspice and arduino-cli paths are local
to the machine and also come from here.
"""

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv

from kiris.paths import ENV_FILE


def load_env(env_file: Path = ENV_FILE) -> None:
    """Load `.env` into the process environment without overriding set variables."""
    load_dotenv(env_file, override=False)


def _setting(name: str, environ: Mapping[str, str] | None) -> str | None:
    env = os.environ if environ is None else environ
    value = env.get(name, "").strip()
    return value or None


def serial_port(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the Uno's serial port from `KIRIS_PORT`, or None to use the fake instrument.

    A blank value counts as unset, so the `.env.example` template selects the fake.
    """
    return _setting("KIRIS_PORT", environ)


def ltspice_exe(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the LTspice executable from `LTSPICE_EXE`, or None if not configured."""
    return _setting("LTSPICE_EXE", environ)


def arduino_cli(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the arduino-cli executable from `ARDUINO_CLI`, or None to use the IDE's copy."""
    return _setting("ARDUINO_CLI", environ)


def ltspice_lib(environ: Mapping[str, str] | None = None) -> str | None:
    """Return LTspice's library folder (holding sub/ and cmp/) from `LTSPICE_LIB`, or None."""
    return _setting("LTSPICE_LIB", environ)
