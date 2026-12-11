"""Reading run folders from `data/raw/` back: metadata, serial log and jig codes.

Read-only (AGENTS.md hard rule 1). A folder is accepted only if its metadata.json
passes `kiris.runs.validate` and its CSV agrees with the serial log line for line,
so an analysis never runs on a damaged or hand-edited run.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt

from kiris import protocol, runs

IntArray = npt.NDArray[np.int64]
JIG_HEADER = "take,round,code,top,mid,bot"


class RawDataError(ValueError):
    """A run folder is incomplete or inconsistent."""


@dataclass(frozen=True)
class LogEntry:
    """One serial.log line: when, '>' (PC to Uno) or '<' (Uno to PC), and the text."""

    time: datetime
    direction: str
    text: str


@dataclass(frozen=True)
class JigRun:
    """An E0-style run: every jig round grouped by take, with its time and DAC code."""

    folder: Path
    meta: dict[str, object]
    takes: tuple[IntArray, ...]  # each (rounds, 3): top, mid, bottom codes
    codes: tuple[int, ...]  # spare DAC code (CH 6) per take
    times: tuple[tuple[datetime, ...], ...]  # receive time of each round, per take
    slow: int  # conversions that needed polling, summed over the run (DR-16)


def parse_log(text: str) -> list[LogEntry]:
    """serial.log lines `<ISO time> <direction> <text>` (kiris.instrument.LogLine)."""
    entries: list[LogEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split(" ", 2)
        if len(parts) < 2 or parts[1] not in ("<", ">"):
            raise RawDataError(f"serial.log line {number} is malformed")
        entries.append(LogEntry(datetime.fromisoformat(parts[0]), parts[1], (parts[2:] or [""])[0]))
    return entries


def read_metadata(folder: Path) -> dict[str, object]:
    """metadata.json, checked against the schema."""
    meta = json.loads((folder / "metadata.json").read_text())
    if not isinstance(meta, dict):
        raise RawDataError(f"{folder.name}: metadata.json is not an object")
    errors = runs.validate(meta)
    if errors:
        raise RawDataError(f"{folder.name}: " + "; ".join(errors))
    if meta["run_id"] != folder.name:
        raise RawDataError(f"{folder.name}: run_id {meta['run_id']} does not match the folder")
    return meta


def parse_jig_csv(text: str) -> tuple[list[IntArray], list[int]]:
    """jig.csv to per-take code arrays and the CH 6 code of each take."""
    lines = text.splitlines()
    if not lines or lines[0] != JIG_HEADER:
        raise RawDataError("jig.csv has the wrong header")
    rows = np.array([[int(v) for v in line.split(",")] for line in lines[1:]], dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 6:
        raise RawDataError("jig.csv rows need 6 columns")
    takes: list[IntArray] = []
    codes: list[int] = []
    for take in range(1, max(rows[:, 0].tolist()) + 1):
        block = rows[rows[:, 0] == take]
        if len(block) == 0 or list(block[:, 1]) != list(range(1, len(block) + 1)):
            raise RawDataError(f"jig.csv take {take} is missing rounds")
        if len(set(block[:, 2].tolist())) != 1:
            raise RawDataError(f"jig.csv take {take} has more than one DAC code")
        takes.append(block[:, 3:6])
        codes.append(int(block[0, 2]))
    return takes, codes


def load_jig_run(folder: Path) -> JigRun:
    """A jig run folder, cross-checked: every CSV round must be a `J` line in the log."""
    meta = read_metadata(folder)
    takes, codes = parse_jig_csv((folder / "jig.csv").read_text())
    log = parse_log((folder / "serial.log").read_text())
    received = [(e.time, protocol.parse_line(e.text)) for e in log if e.direction == "<"]
    rounds = [(t, r.codes) for t, r in received if isinstance(r, protocol.Round) and r.tag == "J"]
    ends = [r for _t, r in received if isinstance(r, protocol.End) and r.command == "JIG"]
    flat = [tuple(int(v) for v in row) for take in takes for row in take]
    logged = [c for _t, c in rounds]
    # A run stopped by a fault (kiris.capture) may log rounds of the failed take that
    # never reached jig.csv; anything else must match line for line.
    stopped = "[stopped at take" in str(meta["notes"])
    if logged[: len(flat)] != flat or (len(logged) != len(flat) and not stopped):
        raise RawDataError(f"{folder.name}: jig.csv does not match the J lines in serial.log")
    times: list[tuple[datetime, ...]] = []
    start = 0
    for take in takes:
        times.append(tuple(t for t, _c in rounds[start : start + len(take)]))
        start += len(take)
    return JigRun(
        folder=folder,
        meta=meta,
        takes=tuple(takes),
        codes=tuple(codes),
        times=tuple(times),
        slow=sum(end.slow for end in ends),
    )
