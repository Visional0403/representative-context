"""Measure how well sampled attention represents the dense feature distribution."""

from functools import lru_cache
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import softmax, xlogy

from representative_context.layouts import make_ranks, region_order


def feature_groups(v):
    """Assign values to 16 groups with standardized k-means++ and ten updates."""
    # Fit groups without using any attention weights.
    rng = np.random.default_rng(42)
    n = len(v)
    x = np.asarray(v, dtype="float64")
    sigma = x.std(0)
    sigma[sigma < 1e-12] = 1
    x = (x - x.mean(0)) / sigma
    train = x if n <= 4096 else x[rng.choice(n, 4096, replace=False)]
    centers = [train[rng.integers(len(train))]]
    cur = np.full(len(train), np.inf)
    for i in range(1, 16):
        cur = np.minimum(cur, ((train - centers[-1]) ** 2).sum(-1))
        centers.append(
            train[rng.choice(len(train), p=cur / cur.sum())]
            if cur.sum() > 0
            else train[i % len(train)]
        )
    centers = np.array(centers)

    def assign(t):
        return np.argmin((centers**2).sum(1) - 2 * t @ centers.T, axis=1)

    for _ in range(10):
        groups = assign(train)
        for j in range(16):
            if np.any(groups == j):
                centers[j] = train[groups == j].mean(0)
    return np.concatenate(
        [assign(x[t : t + 32768]) for t in range(0, n, 32768)]
    ).astype("uint8")


def shares(labels, weights):
    return np.bincount(labels, weights=weights, minlength=16)


def discrepancy(labels, p, ids):
    weights = p[ids] / p[ids].sum()
    return 0.5 * np.abs(shares(labels, p) - shares(labels[ids], weights)).sum()


def decompose(scores, values, labels, samples):
    """Resolve normalized squared error into group, within-group and cross terms."""
    p = softmax(np.asarray(scores, dtype=float))
    v = np.asarray(values, dtype=float)
    dense = p @ v
    scale = max(np.linalg.norm(dense), 1e-8)
    base = shares(labels, p)
    weighted = (np.arange(16)[:, None] == labels) * p
    means = (weighted @ v) / np.where(base > 0, base, 1)[:, None]
    weights = softmax(np.asarray(scores, dtype=float)[samples], axis=1)
    mass = np.stack([shares(labels[s], w) for s, w in zip(samples, weights)])
    between = (mass - base) @ means / scale
    within = (
        np.einsum("ij,ijk->ik", weights, v[samples] - means[labels[samples]]) / scale
    )
    return dict(
        mix=0.5 * np.abs(mass - base).sum(1),
        error=np.linalg.norm(between + within, axis=1),
        between=(between**2).sum(1),
        within=(within**2).sum(1),
        cross=2 * (between * within).sum(1),
    )


def spatial_gap(ids, h, w):
    missing = np.ones(h * w, dtype=bool)
    missing[ids] = False
    return distance_transform_edt(missing.reshape(h, w)).mean()


def top_keys(scores, cell, keep, shape, regional=False):
    """Charge the mapped position to the quota and break score ties by key index."""
    s = scores.copy()
    s[cell] = np.inf
    if regional:
        if keep % 32:
            raise ValueError("A regional budget must be a multiple of 32.")
        order = region_order(*shape)
        local = np.argsort(-s[order], kind="stable")[:, : keep // 32]
        return np.take_along_axis(order, local, axis=1).ravel()
    selected = np.argpartition(-s, keep - 1)[:keep]
    threshold = s[selected].min()
    if (s == threshold).sum() > (s[selected] == threshold).sum():
        above = np.flatnonzero(s > threshold)
        selected = np.r_[above, np.flatnonzero(s == threshold)[: keep - len(above)]]
    return selected


@lru_cache(maxsize=32)
def fixed_masks(h, w, keep, layout, seed):
    """Rank modulo the group count assigns each query cell to one shared mask."""
    groups, rest = divmod(h * w, keep)
    if rest or not groups:
        raise ValueError("The matched layouts require equal group sizes.")
    if layout == "clustered16":
        from .motion_context import native_cover_ranks

        ranks = native_cover_ranks(h, w, groups, seed)
    else:
        ranks = make_ranks(h, w, keep, layout, seed)
    members = np.argsort(ranks).reshape(keep, groups).T.copy()
    gaps = np.array([spatial_gap(s, h, w) for s in members])
    return np.asarray(ranks) % groups, members, gaps


def spatial_variation(v, h, w, b):
    step = max(1, round(math.sqrt(h * w / b)))
    x = v.reshape(h, w, -1)
    v0 = float(v.var(0).sum())
    if v0 < 1e-20:
        return 0.0
    d1 = np.square(x[step:, :, :] - x[:-step, :, :]).sum()
    d2 = np.square(x[:, step:, :] - x[:, :-step, :]).sum()
    return float((d1 + d2) / ((h - step) * w + (w - step) * h) / (2 * v0))


LAYOUTS = ("dispersed32", "grid", "balanced_random", "anchored_topk", "clustered16")


def measurements(
    scores, values, cells, shape, keep, offset=0, layouts=LAYOUTS, seed=42
):
    """Yield one row per head, query and layout for a frozen attention operation."""
    h, w = shape
    for head, (logits, v) in enumerate(zip(scores, values, strict=True)):
        v = np.asarray(v, dtype=float)
        labels = feature_groups(v)
        probabilities = softmax(logits.astype(float), axis=1)
        reference = probabilities @ v
        concentration = 1 + xlogy(probabilities, probabilities).sum(1) / np.log(h * w)
        contrast = spatial_variation(v, h, w, keep)
        for layout in layouts:
            dynamic = layout in ("anchored_topk", "regional_topk")
            if not dynamic:
                groups, masks, gaps = fixed_masks(h, w, keep, layout, seed + offset)
            for index, cell in enumerate(cells):
                if dynamic:
                    ids = top_keys(
                        logits[index], cell, keep, shape, layout == "regional_topk"
                    )
                    gap = spatial_gap(ids, h, w)
                else:
                    ids, gap = masks[groups[cell]], gaps[groups[cell]]
                p = probabilities[index]
                mass = p[ids].sum()
                dense = reference[index]
                error = np.linalg.norm((p[ids] / mass) @ v[ids] - dense) / max(
                    np.linalg.norm(dense), 1e-8
                )
                yield dict(
                    head=head,
                    query=index,
                    layout=layout,
                    mass=mass,
                    gap=gap,
                    gap_norm=gap / math.hypot(h - 1, w - 1),
                    concentration=concentration[index],
                    contrast=contrast,
                    ratio=keep / (h * w),
                    mix=discrepancy(labels, p, ids),
                    error=error,
                )


def split_channels(logits, values, cells, shape, keep, offset=0):
    """Use alternate channels for grouping and for measuring error, then reverse."""
    groups, masks, _ = fixed_masks(*shape, keep, "dispersed32", 42 + offset)
    for head, (scores, v) in enumerate(zip(logits, values, strict=True)):
        v = np.asarray(v, dtype=float)
        for fold in (0, 1):
            lab = feature_groups(v[:, fold::2])
            other = v[:, 1 - fold :: 2]
            for index, cell in enumerate(cells):
                pair = np.stack(
                    [masks[groups[cell]], top_keys(scores[index], cell, keep, shape)]
                )
                read = decompose(scores[index], other, lab, pair)
                yield dict(
                    head=head,
                    query=index,
                    fold=fold,
                    mix=read["mix"][0] - read["mix"][1],
                    error=read["error"][0] - read["error"][1],
                )
