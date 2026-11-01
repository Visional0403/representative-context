"""Fit on one model and compare attention samples on independent inputs."""

from itertools import combinations
import numpy as np
import pandas as pd
from .representativeness import LAYOUTS

FEATURES = ["mass", "gap_norm", "concentration", "contrast", "ratio", "mix"]
KEYS = ["source", "layer", "head", "query"]
TOL = 1e-6


def fit_ridge(frame):
    """Fit three nested log-error models with the same training-only scaling."""
    y = np.log1p(frame["error"].to_numpy())
    models = {}
    for name, n in (("M1", 1), ("M2", 5), ("M3", 6)):
        x = frame[FEATURES[:n]].to_numpy()
        mean, scale = x.mean(0), x.std(0)
        if np.any(scale == 0):
            raise ValueError(
                "Training requires variable features across layers and layouts."
            )
        z = (x - mean) / scale
        slope = np.linalg.solve(
            z.T @ z / len(x) + 0.01 * np.eye(n), z.T @ (y - y.mean()) / len(x)
        )
        models[name] = (mean, scale, slope, y.mean())
    return models


def compare(frame, models):
    """Return source-level ranking fractions and absolute errors for all ten pairs."""
    table = frame.copy()
    for name, (mean, scale, slope, intercept) in models.items():
        x = frame[FEATURES[: len(mean)]].to_numpy()
        table[name] = np.maximum(0, np.expm1(((x - mean) / scale) @ slope + intercept))
    data = table.set_index(KEYS + ["layout"])[
        ["error", "mix", "mass", *models]
    ].unstack("layout")
    if set(data.error.columns) != set(LAYOUTS) or data.isna().any().any():
        raise ValueError("Every query and head must have all five layouts.")
    summary = {}
    pairs = []
    for left, right in combinations(LAYOUTS, 2):
        delta = data.xs(left, level="layout", axis=1) - data.xs(
            right, level="layout", axis=1
        )
        if left == "dispersed32" and right in ("grid", "anchored_topk"):
            ok = (delta.error.abs() > TOL) & (delta.mix.abs() > TOL)
            summary[right + "_mix"] = (
                (delta.error * delta.mix > 0).where(ok).groupby(level="source").mean()
            )
            if right == "anchored_topk":
                both = ok & (delta.mass.abs() > TOL)
                summary["anchored_topk_mass"] = (
                    (delta.error * delta.mass < 0)
                    .where(both)
                    .groupby(level="source")
                    .mean()
                )
        pairs.append(delta)
    delta = pd.concat(pairs)
    decisive = (delta[["M2", "M3"]].abs() > TOL).all(axis=1) & (delta.error.abs() > TOL)
    for name in models:
        ok = (delta.error.abs() > TOL) & (delta[name].abs() > TOL)
        correct = delta.error * delta[name] > 0
        summary[name + "_accuracy"] = correct.where(ok).groupby(level="source").mean()
        summary[name + "_mae"] = (
            (table[name] - table.error).abs().groupby(table.source).mean()
        )
        if name in ("M2", "M3"):
            summary[name + "_common"] = (
                correct.where(decisive).groupby(level="source").mean()
            )
    result = pd.DataFrame(summary)
    result["change_pp"] = 100 * (result.M3_common - result.M2_common)
    return result


def split_accuracy(frame):
    """Average decisive comparisons within each fold, then give folds equal weight."""
    ok = (frame.error.abs() > TOL) & (frame.mix.abs() > TOL)
    correct = (frame.error * frame.mix > 0).where(ok)
    return correct.groupby([frame.source, frame.fold]).mean().unstack().mean(axis=1)
