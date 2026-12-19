"""`make results`: regenerate every result from `data/raw/` (Q15).

Each run folder is dispatched on its metadata's experiment: E0, E1a, C0, BENCH, and
the L1 sweeps C2 and C4 (kiris.experiments.l1_report) so far; later experiments add
their analysis here. Pack runs are analysed together as one selection, keeping the
fixed bags (results/pack; placement.csv only changes through `pack select
--write-placement`). Parts and C1 runs are inputs to the BENCH model
(data/build/bench.json) and are listed, not analysed on their own. Fake runs never
reach data/raw/ (kiris.runs), so everything found is real data.
"""

import sys
from pathlib import Path

from kiris import paths
from kiris.experiments import (
    bench_model,
    bench_report,
    c0_report,
    e0,
    e1a_report,
    l1_report,
    pack,
    pack_bags,
    pack_report,
)
from kiris.rawdata import IncompleteRunError, load_jig_run, read_metadata


def run_folders(raw: Path = paths.RAW_DIR) -> list[Path]:
    """Every run folder (one holding metadata.json), in name order."""
    return sorted(p.parent for p in raw.glob("*/metadata.json"))


def main(raw: Path = paths.RAW_DIR, out: Path = paths.RESULTS_DIR) -> int:
    """Analyse every known run; skip runs stopped early; exit 1 if any folder can't be read."""
    failures = 0
    pack_runs: list[Path] = []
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
            if experiment in ("C2", "C4"):
                print(l1_report.run(folder, str(experiment), out))
                continue
            if experiment == "Pack":
                pack_runs.append(folder)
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
    if pack_runs:
        failures += pack_results(pack_runs, out / "pack")
    if not run_folders(raw):
        print("results: no runs in data/raw/ yet")
    return 1 if failures else 0


def pack_results(folders: list[Path], out: Path) -> int:
    """Re-run the pack selection into results/pack; 1 if it can't be made (Q7)."""
    try:
        complete, skipped = pack.complete_folders(folders)
        for note in skipped:
            print(f"results: pack: {note}")
        selection = pack_bags.selection_for(pack.load_readings(complete, pack.load_remeasure()))
    except (ValueError, OSError) as err:
        print(f"results: pack: {err}", file=sys.stderr)
        return 1
    pack_report.write_results(selection, out)
    print(
        f"results: pack: {len(folders)} runs, {len(selection.excluded)} excluded, "
        f"largest pair mismatch {selection.max_pair_mismatch_percent:.5f}%"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
