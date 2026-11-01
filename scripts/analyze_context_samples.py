"""Measure fixed-query contexts and transfer aggregation-error predictions."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from _bootstrap import ROOT
from representative_context.analysis import representativeness as context
from representative_context.analysis.crossed_layouts import crossed_errors
from representative_context.analysis.matched_context import paired_errors
from representative_context.analysis.reassignment import reassignments
from representative_context.analysis.ranking import compare, fit_ridge, split_accuracy


def rows(folder, analysis):
    if not folder.is_absolute():
        folder = ROOT / folder
    files = sorted(folder.glob("*/*.npz"))
    if not files:
        raise FileNotFoundError(f"No source/layer arrays under {folder}")
    for path in files:
        with np.load(path, allow_pickle=False) as sample:
            shape = tuple(map(int, sample["hw"]))
            b = int(sample["b"])
            cells = sample["ids"]
            scores, v = sample["score"], sample["v"]
            block = int(sample["delta"]) if "delta" in sample else None
            valid = tuple(map(int, sample.get("valid", shape)))
        offset = (
            block
            if block is not None
            else (int(path.stem[1:]) - 1 if path.stem.startswith("b") else 0)
        )
        args = (scores, v, cells, shape, b)
        if analysis == "paired":
            data = paired_errors(*args)
        elif analysis == "crossed":
            data = crossed_errors(scores, v, shape, b)
        elif analysis == "reassign":
            data = reassignments(scores, v, shape, b, valid=valid, block_offset=block)
        elif analysis == "split":
            data = context.split_channels(*args, offset)
        elif analysis == "selection":
            if block is None:
                raise ValueError("The regional quotas apply to segmentation.")
            data = selection(args, offset)
        else:
            data = context.measurements(*args, offset)
        for row in data:
            yield dict(source=path.parent.name, layer=path.stem, **row)


def selection(args, offset):
    for seed in (42, 1729, 20261217):
        layouts = ["balanced_random", "regional_random"]
        if seed == 42:
            layouts.extend(["dispersed32", "anchored_topk", "regional_topk"])
        for row in context.measurements(*args, offset, layouts, seed):
            yield dict(seed=seed, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "analysis",
        choices=[
            "selection",
            "paired",
            "layouts",
            "split",
            "transfer",
            "reassign",
            "crossed",
        ],
    )
    parser.add_argument(
        "input", type=Path, help="Feature directory or, for transfer, a layouts CSV."
    )
    parser.add_argument(
        "--train", type=Path, help="SegFormer/UAVid layouts CSV for transfer."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    if args.analysis == "transfer":
        if not args.train:
            parser.error("Provide --train for transfer.")
        model = fit_ridge(pd.read_csv(args.train))
        result = compare(pd.read_csv(args.input), model).reset_index()
    else:
        result = pd.DataFrame(rows(args.input, args.analysis))
        if result.empty:
            raise ValueError("No eligible samples.")
        if args.analysis == "split":
            result = split_accuracy(result).rename("accuracy").reset_index()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
