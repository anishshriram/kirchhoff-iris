"""Locations of the project's data sources of truth.

`weights.json` (the network) and `placement.csv` (physical parts and measured
values) are read by every script and never copied by hand (decision Q15).
`data/raw/` is append-only. Paths are derived from the repository root so
scripts behave the same from any working directory.
"""

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = REPO_ROOT / "data"
WEIGHTS_JSON: Path = DATA_DIR / "model" / "weights.json"
PLACEMENT_CSV: Path = DATA_DIR / "build" / "placement.csv"
CALIBRATION_DIR: Path = DATA_DIR / "calibration"
RAW_DIR: Path = DATA_DIR / "raw"
RESULTS_DIR: Path = REPO_ROOT / "results"
ENV_FILE: Path = REPO_ROOT / ".env"
