"""Run folders under `data/raw/` and their `metadata.json`: written once, never changed.

AGENTS.md hard rule 1 and "metadata.json": each run folder is created once, with a
`metadata.json` in the schema below, and nothing in it is ever rewritten (Q15). Files
are opened in exclusive-create mode, so an existing file is never overwritten.

Run IDs are `<experiment>_<local time to the minute>`, e.g. `E0_2026-12-11T14-03`;
a second run in the same minute gets `-2`, `-3`, ... (owner, 2026-12-11). Fake
runs are marked `"fake": true` and refused inside `data/raw/`, so simulated data
never enters the dataset. Beyond the AGENTS.md schema, metadata also records
`firmware_ver` (the full VER line), `firmware_matches_repo` and `fake` (owner,
2026-12-11); `adc.n_avg` is the round count, since the PC does any averaging, and
`adc.mode` the ADC layout (DR-29: `se3` or `diff4`; absent in older runs means se3).
"""

import hashlib
import json
import re
import subprocess
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from kiris import channels, paths, protocol

POWER = ("laptop battery", "charger")
FAKE_POWER = "n/a (fake)"
BOARDS = ("IO", "L1", "L2", "JIG", "BENCH")  # AGENTS.md hard rule 5
GAIN_NAMES = {"1": "GAIN_ONE"}  # VER prints the Adafruit gain index; Q10 uses GAIN_ONE only
MAX_SUFFIX = 99

_GIT = re.compile(r"^[0-9a-f]{7,40}(-dirty)?$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_EXPERIMENT = re.compile(r"^[A-Z][A-Za-z0-9]*$")
_RUN_ID = re.compile(r"^([A-Z][A-Za-z0-9]*)_\d{4}-\d{2}-\d{2}T\d{2}-\d{2}(-\d+)?$")
_FIELDS: dict[str, type | tuple[type, ...]] = {
    "run_id": str,
    "experiment": str,
    "date": str,
    "kiris_git": str,
    "firmware_git": str,
    "placement_version": (str, type(None)),
    "calibration_version": (str, type(None)),
    "boards_present": list,
    "power": str,
    "adc": dict,
    "settle_ms": int,
    "notes": str,
    "firmware_ver": str,
    "firmware_matches_repo": (bool, type(None)),
    "fake": bool,
}


STOP_MARK = "[stopped"  # capture and the experiment scripts note an early stop as "[stopped ...]"


def stopped_early(meta: Mapping[str, object]) -> bool:
    """Whether the run's notes record an early stop (fault or operator)."""
    return STOP_MARK in str(meta.get("notes", ""))


class MetadataError(ValueError):
    """metadata.json would break the AGENTS.md schema."""


class RunFolderError(RuntimeError):
    """A run folder can't be written without breaking the append-only rule."""


def run_id(experiment: str, when: datetime) -> str:
    """`<experiment>_YYYY-MM-DDTHH-MM` in local time (AGENTS.md)."""
    return f"{experiment}_{when:%Y-%m-%dT%H-%M}"


def file_hash(path: Path) -> str | None:
    """SHA-256 of a file, or None if it doesn't exist yet (placement.csv before the picker)."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def tree_hash(root: Path) -> str | None:
    """SHA-256 over every file's relative path and bytes, or None if the folder is absent."""
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _git(*args: str, repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=repo, check=False)


def kiris_git(repo: Path = paths.REPO_ROOT) -> str:
    """HEAD, with `-dirty` if the code that takes or converts data has uncommitted changes."""
    head = _git("rev-parse", "HEAD", repo=repo)
    if head.returncode != 0:
        raise RunFolderError(f"git rev-parse failed: {head.stderr.strip()}")
    status = _git("status", "--porcelain", "--", "kiris", "firmware", repo=repo)
    return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")


def firmware_matches_repo(firmware_git: str, repo: Path = paths.REPO_ROOT) -> bool | None:
    """Whether firmware/ at the Uno's commit equals firmware/ at HEAD; None if unknown."""
    if firmware_git.endswith("-dirty") or not _GIT.match(firmware_git):
        return None
    diff = _git("diff", "--quiet", firmware_git, "HEAD", "--", "firmware", repo=repo)
    return {0: True, 1: False}.get(diff.returncode)


def adc_settings(version: protocol.Version, n_avg: int) -> dict[str, object]:
    """The `adc` block from the firmware's VER settings, with the channel layout (DR-29)."""
    gain = version.settings.get("gain", "?")
    return {
        "gain": GAIN_NAMES.get(gain, f"gain={gain}"),
        "sps": int(version.settings.get("sps", "0")),
        "n_avg": n_avg,
        "mode": version.layout.name,
    }


def se3_only(version: protocol.Version, script: str) -> str | None:
    """Why `script` can't take a run with this firmware: it only knows the se3 layout.

    Checked right after VER, so a diff4 Uno (DR-29) is refused before any DAC moves.
    """
    if version.layout is channels.SE3:
        return None
    return f"{script}: the firmware reads {version.layout.name} (DR-29); {script} reads se3 only"


def build_metadata(
    *,
    experiment: str,
    when: datetime,
    version: protocol.Version,
    boards: list[str],
    power: str,
    n_avg: int,
    notes: str,
    fake: bool,
    repo: Path = paths.REPO_ROOT,
    hold: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """metadata.json for a run taken now with the firmware that answered `version`.

    `hold` is the DR-30 hold's entry (`kiris.hold.HoldResult.as_metadata`), if taken.
    """
    meta: dict[str, object] = {
        "run_id": run_id(experiment, when),
        "experiment": experiment,
        "date": when.isoformat(timespec="seconds"),
        "kiris_git": kiris_git(repo),
        "firmware_git": version.git,
        "placement_version": file_hash(paths.PLACEMENT_CSV),
        "calibration_version": tree_hash(paths.CALIBRATION_DIR),
        "boards_present": boards,
        "power": power,
        "adc": adc_settings(version, n_avg),
        "settle_ms": int(version.settings.get("settle_ms", "0")),
        "notes": notes,
        "firmware_ver": version.line,
        "firmware_matches_repo": None if fake else firmware_matches_repo(version.git, repo),
        "fake": fake,
    }
    if hold is not None:
        meta["hold"] = dict(hold)
    return meta


def _hold_errors(hold: object) -> list[str]:
    """DR-30: the optional `hold` entry: which take, how judged, and the verdict."""
    if not isinstance(hold, dict):
        return ["hold must be an object"]

    def whole(key: str) -> bool:
        v = hold.get(key)
        return isinstance(v, int) and not isinstance(v, bool) and v >= 1

    pp = hold.get("pp_mv")
    limit = hold.get("limit_mv")
    ok = (
        all(whole(k) for k in ("take", "rounds", "window"))
        and isinstance(limit, (int, float))
        and not isinstance(limit, bool)
        and limit > 0
        and isinstance(pp, dict)
        and bool(pp)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pp.values())
        and isinstance(hold.get("ok"), bool)
        and isinstance(hold.get("blocking"), bool)
    )
    if not ok:
        return ["hold needs take, rounds, window (int >= 1), limit_mv, pp_mv, ok and blocking"]
    if hold["rounds"] < hold["window"]:
        return ["hold rounds must be at least its window"]
    return []


def _field_errors(meta: Mapping[str, object]) -> list[str]:
    errors = [f"missing {k}" for k in _FIELDS if k not in meta]
    for key, kind in _FIELDS.items():
        value = meta.get(key)
        # bool is a subclass of int, so True must not pass as settle_ms
        wrong = not isinstance(value, kind) or (kind is int and isinstance(value, bool))
        if key in meta and wrong:
            errors.append(f"{key} has the wrong type")
    return errors


def validate(meta: Mapping[str, object]) -> list[str]:
    """Every way `meta` breaks the schema; empty when it is valid."""
    errors = _field_errors(meta)
    if errors:
        return errors

    def text(key: str) -> str:
        return str(meta[key])

    id_match = _RUN_ID.match(text("run_id"))
    if not _EXPERIMENT.match(text("experiment")):
        errors.append("experiment must look like E0, C0, S2")
    if id_match is None or id_match.group(1) != text("experiment"):
        errors.append("run_id must be <experiment>_YYYY-MM-DDTHH-MM[-n]")
    try:
        if datetime.fromisoformat(text("date")).tzinfo is None:
            errors.append("date needs a UTC offset")
    except ValueError:
        errors.append("date is not ISO-8601")
    if not _GIT.match(text("kiris_git")):
        errors.append("kiris_git must be a commit hash")
    if not (_GIT.match(text("firmware_git")) or text("firmware_git") == "unknown"):
        errors.append("firmware_git must be a commit hash or unknown")
    for key in ("placement_version", "calibration_version"):
        if meta[key] is not None and not _SHA256.match(text(key)):
            errors.append(f"{key} must be a SHA-256 or null")
    boards = meta["boards_present"]
    if not (isinstance(boards, list) and boards and set(boards) <= set(BOARDS)):
        errors.append(f"boards_present must be a non-empty list from {BOARDS}")
    allowed_power = (FAKE_POWER,) if meta["fake"] else POWER
    if text("power") not in allowed_power:
        errors.append(f"power must be one of {allowed_power}")
    adc = meta["adc"]
    if not (
        isinstance(adc, dict)
        and isinstance(adc.get("gain"), str)
        and isinstance(adc.get("sps"), int)
        and isinstance(adc.get("n_avg"), int)
        and adc["n_avg"] >= 1
    ):
        errors.append("adc needs gain (str), sps (int) and n_avg (int >= 1)")
    elif adc.get("mode", channels.DEFAULT_LAYOUT) not in channels.LAYOUTS:
        errors.append(f"adc.mode must be one of {sorted(channels.LAYOUTS)} (absent: se3)")
    if "hold" in meta:
        errors += _hold_errors(meta["hold"])
    return errors


def _inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def write_run(
    root: Path,
    meta: Mapping[str, object],
    files: Mapping[str, str],
    raw_dir: Path = paths.RAW_DIR,
) -> Path:
    """Create a new run folder under root with metadata.json and `files`; return its path.

    The folder name is meta's run_id, with `-2`, `-3`, ... if that minute is taken.
    Raises before writing anything if the metadata is invalid or a fake run targets
    `data/raw/`.
    """
    if meta.get("fake") is True and _inside(root, raw_dir):
        raise RunFolderError("fake runs never go into data/raw/ (append-only dataset)")
    if "metadata.json" in files:
        raise RunFolderError("metadata.json is written from meta")
    errors = validate(meta)
    if errors:
        raise MetadataError("; ".join(errors))
    root.mkdir(parents=True, exist_ok=True)
    base = str(meta["run_id"])
    for n in range(1, MAX_SUFFIX + 1):
        name = base if n == 1 else f"{base}-{n}"
        folder = root / name
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        final = {**meta, "run_id": name}
        with (folder / "metadata.json").open("x") as f:
            json.dump(final, f, indent=2)
            f.write("\n")
        for filename, content in files.items():
            with (folder / filename).open("x") as f:
                f.write(content)
        return folder
    raise RunFolderError(f"more than {MAX_SUFFIX} runs named {base}")
