"""`python -m kiris.experiments.pack select`: the pack selection CLI (Q7, DR-13, DR-21).

Runs whose notes record an early stop are skipped and listed. With fixed bags recorded
(`data/build/pack_bags.json`) the bags are kept; `--update-placement` then rewrites
only rows this script filled, for parts with a later reading (owner, 2026-12-17).
"""

import argparse
import sys
from pathlib import Path

from kiris import paths, placement
from kiris.experiments import pack_bags, pack_report
from kiris.experiments.pack import (
    REMEASURE_FILE,
    PackError,
    complete_folders,
    load_readings,
    load_remeasure,
    select,
    take_parts,
)


def _protected_output(path: Path) -> bool:
    return any(
        path.resolve().is_relative_to(root.resolve())
        for root in (paths.RAW_DIR, paths.CALIBRATION_DIR)
    )


def main(argv: list[str] | None = None) -> int:
    """Select the pack from raw runs; placement changes only with --write- or --update-placement."""
    parser = argparse.ArgumentParser(description="Select matched 10k pack parts from JIG runs")
    parser.add_argument("action", choices=["select"])
    parser.add_argument("--raw-dir", type=Path, default=paths.RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=paths.RESULTS_DIR / "pack")
    parser.add_argument("--placement", type=Path, default=paths.PLACEMENT_CSV)
    parser.add_argument("--write-placement", action="store_true")
    parser.add_argument(
        "--update-placement",
        action="store_true",
        help="rewrite rows this script filled, for parts with a later reading (owner)",
    )
    parser.add_argument("--remeasure", type=Path, default=REMEASURE_FILE)
    parser.add_argument("--bags", type=Path, help="fixed bags (default data/build/pack_bags.json)")
    parser.add_argument(
        "--write-bags", action="store_true", help="record this selection as the fixed bags"
    )
    args = parser.parse_args(argv)
    bags_path = args.bags or pack_bags.BAGS_FILE
    try:
        writes = args.write_placement or args.update_placement
        if args.write_placement and args.update_placement:
            raise PackError("use --write-placement or --update-placement, not both")
        if _protected_output(args.out_dir) or (writes and _protected_output(args.placement)):
            raise PackError("output cannot be inside data/raw or data/calibration")
        folders, skipped = complete_folders(
            sorted(p for p in args.raw_dir.glob("Pack_*") if p.is_dir())
        )
        for note in skipped:
            print(f"pack: {note}")
        readings = load_readings(folders, load_remeasure(args.remeasure))
        bags = pack_bags.read_bags(bags_path)
        if args.write_bags and bags is not None:
            raise PackError(f"{bags_path.name} exists; the bags are already fixed")
        selection = select(readings) if bags is None else pack_bags.fixed(readings, bags)
        rows = placement.read(args.placement) if writes else None
        updated: list[placement.Row] | None = None
        if rows is not None and args.write_placement:
            updated = pack_bags.filled_placement(rows, selection)
        elif rows is not None:
            updated, changed = pack_bags.updated_placement(rows, selection, take_parts(folders))
            print("pack: placement rows updated: " + (", ".join(changed) or "none"))
        pack_report.write_results(selection, args.out_dir)
        if args.write_bags:
            pack_bags.write_bags(selection, bags_path)
        if updated is not None:
            pack_report.atomic_write(args.placement, placement.to_text(updated))
    except (PackError, OSError, ValueError) as error:
        print(f"pack: {error}", file=sys.stderr)
        return 1
    print(
        f"pack: {len(selection.excluded)} excluded; "
        f"largest pair mismatch {selection.max_pair_mismatch_percent:.5f}%"
    )
    for assignment in selection.assignments:
        if assignment.reading.remeasure is not None:
            print(
                f"pack: re-measure #{assignment.reading.number} ({assignment.bag}): "
                f"{assignment.reading.remeasure}"
            )
    return 0
