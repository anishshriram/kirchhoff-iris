"""`make results`: regenerate every result from `data/raw/` (Q15).

Each run folder is dispatched on its metadata's experiment: E0, E1a, C0 and BENCH so
far; later experiments add their analysis here. Parts and C1 runs are inputs to the
BENCH model (data/build/bench.json) and are listed, not analysed on their own. Fake
runs never reach data/raw/ (kiris.runs), so everything found is real data.
"""

import sys
from pathlib import Path

from kiris import paths
from kiris.experiments import bench_model, bench_report, c0_report, e0, e1a_report
from kiris.rawdata import IncompleteRunError, load_jig_run, read_metadata


def run_folders(raw: Path = paths.RAW_DIR) -> list[Path]:
    """Every run folder (one holding metadata.json), in name order."""
    return sorted(p.parent for p in raw.glob("*/metadata.json"))


def main(raw: Path = paths.RAW_DIR, out: Path = paths.RESULTS_DIR) -> int:
    """Analyse every known run; skip runs stopped early; exit 1 if any folder can't be read."""
    failures = 0
    for folder in run_folders(raw):
        try:
            experiment = read_metadata(folder)["experiment"]
            if experiment == "E1a":
                print(e1a_report.report(e1a_report.run(folder, out / "E1a")))
                continue
            if experiment == "C0":
                c0_result = c0_report.run(folder, out / "C0")
                print(c0_report.report(c0_result))
                note = c0_report.check_calibration(c0_result)
                if note:
                    print(note)
                continue
            if experiment == "BENCH":
                print(bench_report.report(bench_report.run(folder, out / "BENCH")))
                continue
            if experiment in ("Parts", "C1"):
                print(f"results: {folder.name}: {bench_model.role_of(folder.name)}")
                continue
            if experiment != "E0":
                print(f"results: {folder.name}: no analysis for {experiment} yet")
                continue
            run = load_jig_run(folder)
            gold, part = e0.meter_values(folder.name, None, None)
            result = e0.analyse(run, gold, part)
            e0.write_results(run, result, out / "E0")
            print(e0.report(result))
        except IncompleteRunError as err:
            print(f"results: {folder.name}: skipped, {err} (notes record an early stop)")
        except (ValueError, OSError) as err:
            failures += 1
            print(f"results: {folder.name}: {err}", file=sys.stderr)
    if not run_folders(raw):
        print("results: no runs in data/raw/ yet")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
