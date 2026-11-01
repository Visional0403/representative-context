"""Trace matched final-operation samples, or compare two full Sintel trajectories."""

import argparse
from pathlib import Path
import numpy as np
import torch

from _bootstrap import ROOT
from representative_context.adapters.selection import extract_qkv
from representative_context.analysis.context import task_counts
from representative_context.analysis.matched_context import last_operation
from representative_context.analysis.task_tolerance import (
    flow_contrast,
    flow_rankings,
    paired_test,
)
from representative_context.runtime import read_config, set_seed, write_json


def segmentation(case):
    from representative_context.analysis.segmentation import SegmentationAdapter

    adapter = SegmentationAdapter(case, ROOT)
    adapter.mode(None)
    core = adapter.targets[-1][-1]
    for index in adapter.indices:
        window, truth, item = adapter.window(index)
        branches = {}

        def capture(module, inputs, output):
            q, k, v, h, w = extract_qkv(module, *inputs)
            values, item["aggregation"] = last_operation(q[0], k[0], v[0], (h, w), 512)
            for name, z in values.items():
                branches[name] = module.out_proj(
                    z.transpose(0, 1).reshape_as(inputs[0])
                )

        def predict(hook):
            handle = core.register_forward_hook(hook)
            try:
                _, logits = adapter.decode(adapter.model.backbone(window))
                return logits.argmax(1)[0].byte().cpu().numpy()
            finally:
                handle.remove()

        dense = predict(capture)
        record = {"source": item["scene"], "aggregation": item["aggregation"]}
        for name, branch in branches.items():
            pred = predict(lambda *args: branch)
            cube = task_counts(truth, dense, pred, adapter.classes)
            unchanged = np.trace(cube.sum(0))
            record[name] = dict(
                miou=cube.sum(1).tolist(),
                disagreement=[int(cube.sum() - unchanged), int(cube.sum())],
            )
        yield record


def final_motion(evaluator, pair):
    from representative_context.analysis.motion_context import prediction, measures

    model = evaluator.model
    first, second, gt, padder = evaluator.inputs(pair)
    branches = {}
    record = dict(source=pair["source_group"])

    def attend(module, inputs, output):
        nonlocal q, k
        q, k = (
            t.flatten(2).transpose(1, 2) for t in module.to_qk(inputs[0]).chunk(2, 1)
        )

    def aggregate(module, inputs, output):
        nonlocal step
        step += 1
        if step != 12:
            return
        if arm is not None:
            return branches[arm]
        fmap = inputs[1]
        v = module.to_v(fmap).flatten(2).transpose(1, 2)
        values, record["aggregation"] = last_operation(
            q, k, v, tuple(fmap.shape[-2:]), 1760, motion=True
        )
        for name, z in values.items():
            branches[name] = fmap + module.gamma * z.transpose(1, 2).reshape_as(fmap)

    q = k = None
    handles = [
        model.att.register_forward_hook(attend),
        model.update_block.aggregator.register_forward_hook(aggregate),
    ]
    try:
        for arm in (None, "low", "high", "value_low", "value_high"):
            step = 0
            _, pred = model(first, second, iters=12, test_mode=True)
            current = prediction(pred, padder)
            if arm is None:
                dense = current
            else:
                result = measures(current, dense, gt)
                record[arm] = {
                    "distance": result["mean_flow_change"],
                    "epe": result["GT_EPE"],
                }
    finally:
        for handle in handles:
            handle.remove()
    return record


def motion():
    from representative_context.analysis.cross_task_models import GMAEvaluator

    scenes = read_config(
        ROOT / "results/02_mechanisms/cross_task/gma/measurements.json"
    )["declared_scenes"]
    # The four regression examples precede the other scenes for seeded resampling.
    anchors = read_config(
        ROOT / "results/03_theory/regression/gma_sintel/measurements.json"
    )["pairs"]
    lead = [p["scene"] for p in anchors]
    by_scene = {row["source_group"]: row for row in scenes}
    evaluator = GMAEvaluator(ROOT)
    for scene in lead + sorted(set(by_scene) - set(lead)):
        yield final_motion(evaluator, by_scene[scene])


def all_flows():
    from representative_context.adapters.motion import (
        MotionAttention,
        MotionAggregation,
    )
    from representative_context.analysis.motion_context import (
        NativeCoverAttention,
        prediction,
    )
    from representative_context.analysis.cross_task_models import GMAEvaluator
    from representative_context.tasks.motion import MotionTask

    cfg = read_config(ROOT / "configs/gma_sintel/validation.json")
    evaluator = GMAEvaluator(ROOT)
    task = MotionTask(ROOT / cfg["data_root"], ROOT / cfg["source"])
    model = evaluator.model
    att, agg = model.att, model.update_block.aggregator
    probe = MotionAggregation(agg).eval()
    layouts = [
        (att, agg),
        (MotionAttention(att, "sparse", 2048, 42).eval(), probe),
        (NativeCoverAttention(att, "sparse", 2048, 42).eval(), probe),
    ]
    declared = read_config(
        ROOT / "results/02_mechanisms/cross_task/gma/measurements.json"
    )
    middle = {row["pair"][2] for row in declared["declared_scenes"]}
    records = []
    for row in task.rows:
        scene = row["scene"]
        pair = ["final", scene, row["first"], row["second"], row["flow"]]
        first, second, truth, padder = evaluator.inputs({"pair": pair})
        output = []
        for module, aggregation in layouts:
            model.att = module
            model.update_block.aggregator = aggregation
            _, pred = model(first, second, iters=12, test_mode=True)
            output.append(prediction(pred, padder))
        records.append(
            dict(
                scene=scene,
                id=row["id"],
                middle=row["first"] in middle,
                **flow_contrast(*output, truth)
            )
        )
    return dict(
        pairs=records,
        all=flow_rankings(records),
        middle=flow_rankings([row for row in records if row["middle"]]),
    )


def summarize(records, metrics):
    report = {}
    for key in metrics:
        low, high = ([row[arm][key] for row in records] for arm in ("low", "high"))
        report[key] = paired_test(low, high, key)
    aggregation = {}
    for group in ("joint", "values", "tighter_match"):
        rows = [
            r["aggregation"][group]
            for r in records
            if r["aggregation"][group]["low"] is not None
        ]
        if rows:
            comparison = paired_test(
                [r["low"] for r in rows], [r["high"] for r in rows], "error"
            )
            comparison["sources"] = len(rows)
            comparison["reduction_percent"] = (
                100 * (1 - comparison["low"] / comparison["high"])
                if comparison["high"]
                else None
            )
            aggregation[group] = comparison
    return dict(samples=records, paired=report, aggregation=aggregation)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=(
            "segformer_uavid",
            "twins_cityscapes",
            "twins_uavid",
            "gma",
            "flow_rankings",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    set_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    if args.case == "flow_rankings":
        result = all_flows()
    elif args.case == "gma":
        result = summarize(list(motion()), ("distance", "epe"))
    else:
        result = summarize(list(segmentation(args.case)), ("disagreement", "miou"))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
