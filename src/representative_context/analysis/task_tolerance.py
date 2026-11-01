"""Source-level comparisons for visual predictions and downstream readouts."""

from itertools import product
import numpy as np
from .framework import regression_decomposition


def grouped_interval(values, sources, *, seed=42, equal_sources=False):
    """Resample independent sources and retain all observations from each draw."""
    groups, index, counts = np.unique(sources, return_inverse=True, return_counts=True)
    totals = np.bincount(index, weights=values)
    if equal_sources:
        totals = totals / counts
        counts = np.ones_like(counts)
    draw = np.random.default_rng(seed).integers(len(groups), size=(5000, len(groups)))
    boot = totals[draw].sum(1) / counts[draw].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        mean=float(totals.sum() / counts.sum()), lower=float(lo), upper=float(hi)
    )


def flow_contrast(dense, dispersed, clustered, truth):
    """Dispersed minus clustered using the same dense prediction and valid pixels."""
    a, b = [
        regression_decomposition(dense, output, truth)[0]
        for output in (dispersed, clustered)
    ]
    return {
        key: a[key] - b[key]
        for key in (
            "perturbation_energy",
            "residual_cross_term",
            "sparse_mse",
            "sparse_epe",
        )
    }


def flow_rankings(records):
    """Report near ties and rank reversals with both frame-pair and scene weighting."""
    scene = [r["scene"] for r in records]
    x, y, z = (
        np.asarray([r[k] for r in records])
        for k in ("perturbation_energy", "sparse_mse", "sparse_epe")
    )
    tol = 1e-5
    outputs = {}
    for name, metric in (("mse", y), ("epe", z)):
        tie = (np.abs(x) <= tol) | (np.abs(metric) <= tol)
        opposite = (np.signbit(x) != np.signbit(metric)) & ~tie
        outputs[name] = dict(
            near_ties=int(tie.sum()),
            closer_better=int(((x < -tol) & (metric < -tol)).sum()),
            closer_worse=int(((x < -tol) & (metric > tol)).sum()),
            farther_better=int(((x > tol) & (metric < -tol)).sum()),
            farther_worse=int(((x > tol) & (metric > tol)).sum()),
            per_pair_percent=grouped_interval(100.0 * opposite, scene),
            per_scene_percent=grouped_interval(
                100.0 * opposite, scene, equal_sources=True
            ),
        )
    return outputs


def scale_changes(records, *, seed, factor=1.0):
    """Compare changes in pixel MAE and absolute error of the image mean."""
    sources = [r["source"] for r in records]
    target, dense, sparse, dense_mae, sparse_mae = np.array(
        [[r[key] for r in records] for key in (
            "target_mean", "dense_mean", "sparse_mean", "dense_local", "sparse_local"
        )], dtype=np.float64
    )
    local = (sparse_mae - dense_mae) * factor
    whole = (np.abs(sparse - target) - np.abs(dense - target)) * factor
    drift = np.abs(sparse - dense) * factor
    # Form the paired difference per image before resampling the same sources.
    return dict(
        pixel_change=grouped_interval(local, sources, seed=seed),
        image_change=grouped_interval(whole, sources, seed=seed),
        image_drift=grouped_interval(drift, sources, seed=seed),
        pixel_minus_image=grouped_interval(local - whole, sources, seed=seed),
        pixel_worse_image_better=int(np.count_nonzero((local > 0) & (whole < 0))),
        samples=len(records),
        sources=len(set(sources)),
    )


def paired_test(low, high, metric):
    """Swap labels within sources and recompute the pooled endpoint for every draw."""
    a, b = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    n = len(a)

    def score(x):
        if metric == "miou":
            tp = np.diagonal(x, axis1=-2, axis2=-1)
            union = x.sum(-1) + x.sum(-2) - tp
            return 100 * (tp / np.maximum(union, 1)).sum(-1) / (union > 0).sum(-1)
        if metric == "disagreement":
            return 100 * x[..., 0] / x[..., 1]
        return x / n

    aa, bb = a.sum(0), b.sum(0)
    delta = score(aa) - score(bb)
    if n <= 15:
        weights = np.array(list(product([0, 1], repeat=n)))
        change = np.tensordot(weights, b - a, axes=(1, 0))
        trials = score(aa + change) - score(bb - change)
        p = np.mean(abs(trials) >= abs(delta) - 1e-12)
    else:
        if a.ndim != 1:
            raise ValueError("The Monte Carlo test expects one scalar per scene.")
        signs = 2 * np.random.default_rng(42).integers(2, size=(100000, n)) - 1
        p = (1 + (np.abs(signs @ (a - b) / n) >= abs(delta) - 1e-12).sum()) / 100001
    draw = np.random.default_rng(42).integers(n, size=(5000, n))
    lo, hi = np.quantile(score(a[draw].sum(1)) - score(b[draw].sum(1)), [0.025, 0.975])
    return dict(
        low=float(score(aa)),
        high=float(score(bb)),
        change=float(delta),
        lower=float(lo),
        upper=float(hi),
        p=float(p),
    )


def holm(p):
    """Adjust one family of source-paired tests for multiple comparisons."""
    order = np.argsort(p)
    adjusted = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return adjusted[order.argsort()]
