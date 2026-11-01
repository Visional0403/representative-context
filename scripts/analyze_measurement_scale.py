"""Compare pixel and whole-image errors in Figure 6ab-ad."""

import argparse
import csv
import gzip
from pathlib import Path

from _bootstrap import ROOT
from representative_context.analysis.prediction_records import pair_reports
from representative_context.analysis.task_tolerance import scale_changes
from representative_context.runtime import read_config, write_json


CASES = {
    "cave": ("fusformer_cave", "nm", 1.0),
    "tcd_tiled": ("segformer_oam_tcd", "percentage points", 1.0),
    "glpn_nyu": ("glpn_nyu", "mm", 1000.0),
}


def published_pairs(name, profile):
    path = ROOT / "results/context_and_tolerance/readouts" / f"{name}.csv.gz"
    groups = sorted({r["group"] for r in profile["samples"]})
    codes = {g: f"s{i:03d}" for i, g in enumerate(groups)}
    expected = {str(r["id"]): codes[r["group"]] for r in profile["samples"]}
    budgets = {k: [] for k in range(12, 18)}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            budgets[int(row["k"])].append(row)
    for k, rows in budgets.items():
        if len(rows) != len(expected) or {r["id"]: r["source"] for r in rows} != expected:
            raise ValueError(f"Unexpected sample or source coverage for {name} at k={k}.")
    return budgets


def evaluated_pairs(dense, sparse, profile):
    pair_reports(dense, sparse)
    groups = {r["input_id"]: r["group"] for r in profile["samples"]}
    if sorted(str(s["id"]) for s in dense["samples"]) != sorted(groups):
        raise ValueError("The evaluation must cover the full measurement split.")
    rows = []
    for d, s in zip(dense["samples"], sparse["samples"]):
        a, = d["application_readouts"]
        b, = s["application_readouts"]
        if a["valid_pixels"] != b["valid_pixels"] or a["target"] != b["target"]:
            raise ValueError("Dense and sparse readouts must share the reference mask.")
        rows.append(dict(
            source=groups[str(d["id"])], target_mean=a["target"],
            dense_mean=a["prediction"], sparse_mean=b["prediction"],
            dense_local=a["pixel_mae"], sparse_local=b["pixel_mae"],
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--sparse", type=Path, nargs="+")
    args = parser.parse_args()
    if bool(args.dense) != bool(args.sparse):
        parser.error("Provide both dense and sparse evaluations or neither.")
    profiles = read_config(ROOT / "configs/applications/readouts.json")
    if args.dense:
        dense = read_config(args.dense)
        case = dense["case"]
        if case not in CASES:
            parser.error(f"No paired measurement for {case}.")
        pairs = {case: {}}
        for path in args.sparse:
            sparse = read_config(path)
            k = sparse["k"]
            if k in pairs[case]:
                parser.error(f"Duplicate budget k={k}.")
            pairs[case][k] = evaluated_pairs(dense, sparse, profiles[case])
    else:
        pairs = {case: published_pairs(spec[0], profiles[case]) for case, spec in CASES.items()}

    report = {}
    for case, budgets in pairs.items():
        _, unit, factor = CASES[case]
        seed = profiles[case]["seed"]
        report[case] = {
            k: dict(unit=unit, **scale_changes(rows, seed=seed, factor=factor))
            for k, rows in budgets.items()
        }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
