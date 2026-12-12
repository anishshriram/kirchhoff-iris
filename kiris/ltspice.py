"""Running LTspice in batch mode and reading its results (S4, Q14).

The only module that starts LTspice. The executable comes from `LTSPICE_EXE` and the
folder holding LTspice's `sub/` and `cmp/` libraries from `LTSPICE_LIB` (local
settings, read from `.env`); without them, simulations stop with a message. Results
are read with spicelib (stack): one dict of traces per `.step`, keyed by trace name as
LTspice writes it (`V(h2)`, `I(R1)`, `time`).
"""

import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from spicelib import RawRead

from kiris import config
from kiris.convert import FloatArray
from kiris.spice import LIB_LINK

Traces = dict[str, FloatArray]
TIMEOUT_S = 600


class LtspiceError(RuntimeError):
    """LTspice is not set up, failed, or wrote no usable results."""


@dataclass(frozen=True)
class Setup:
    """Where LTspice and its libraries are on this machine."""

    exe: Path
    lib: Path


def setup(environ: Mapping[str, str] | None = None) -> Setup:
    """LTspice from `LTSPICE_EXE` and `LTSPICE_LIB`, checked to exist."""
    exe, lib = config.ltspice_exe(environ), config.ltspice_lib(environ)
    if exe is None or lib is None:
        raise LtspiceError("set LTSPICE_EXE and LTSPICE_LIB in .env (see .env.example)")
    found = Setup(Path(exe), Path(lib))
    if not found.exe.is_file():
        raise LtspiceError(f"LTSPICE_EXE {found.exe} is not a file")
    if not (found.lib / "sub").is_dir() or not (found.lib / "cmp").is_dir():
        raise LtspiceError(f"LTSPICE_LIB {found.lib} has no sub/ and cmp/ folders")
    return found


def log_text(raw: bytes) -> str:
    """An LTspice log as text: UTF-16LE on macOS LTspice 17, plain bytes elsewhere."""
    if raw[1:2] == b"\x00" or raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16-le", errors="replace").lstrip("﻿")
    return raw.decode("utf-8", errors="replace")


_BAD = ("error", "fatal", "singular matrix", "time step too small", "failed")
# Steps LTspice takes on its way to an operating point; failing one is not a failure.
_RECOVERED = ("direct newton iteration failed", "gmin stepping failed", "source stepping failed")


def log_errors(text: str) -> list[str]:
    """The lines of a log that mean the run failed or its results can't be trusted.

    A failed Newton, Gmin or source step is only an error if no later method found
    the operating point (the log then also says it failed outright, or no .raw exists).
    """
    found = []
    for line in text.splitlines():
        low = line.lower()
        if any(b in low for b in _BAD) and not any(r in low for r in _RECOVERED):
            found.append(line.strip())
    return found


def read_raw(path: Path) -> list[Traces]:
    """Every trace of a .raw file, one dict per step (a single dict if nothing is stepped)."""
    raw = RawRead(path, verbose=False)
    names = raw.get_trace_names()
    return [
        {n: np.asarray(raw.get_wave(n, step), dtype=np.float64) for n in names}
        for step in raw.get_steps()
    ]


def link_lib(found: Setup, folder: Path) -> None:
    """Point `folder`/lib at LTspice's library folder (git-ignored; see spice.LIB_LINK)."""
    link = folder / LIB_LINK
    if link.is_symlink() and link.resolve() == found.lib.resolve():
        return
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise LtspiceError(f"{link} exists and is not a link")
    link.symlink_to(found.lib, target_is_directory=True)


def run(found: Setup, netlist: str, folder: Path, name: str) -> list[Traces]:
    """Write `name`.cir in `folder`, simulate it, and return its traces.

    `netlist` is the text from `spice.Netlist.text`, which finds the libraries through
    the `lib` link in `folder`.
    """
    folder.mkdir(parents=True, exist_ok=True)
    link_lib(found, folder)
    cir = folder / f"{name}.cir"
    cir.write_text(netlist)
    for stale in (folder / f"{name}.raw", folder / f"{name}.log"):
        stale.unlink(missing_ok=True)
    try:
        subprocess.run(
            [str(found.exe), "-b", cir.name],
            cwd=folder,
            check=False,
            capture_output=True,
            timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise LtspiceError(f"{name}: LTspice ran longer than {TIMEOUT_S} s") from exc
    log = folder / f"{name}.log"
    errors = log_errors(log_text(log.read_bytes())) if log.is_file() else ["no log written"]
    raw = folder / f"{name}.raw"
    if errors or not raw.is_file():
        raise LtspiceError(f"{name}: {'; '.join(errors) or 'no .raw written'} (see {log})")
    return read_raw(raw)
