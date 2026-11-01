"""Pair samples on scores and geometry before inspecting aggregation outcomes."""

from functools import lru_cache
import numpy as np
from scipy.special import softmax

from .cross_task import anchors, quadrant_order
from .representativeness import decompose, feature_groups, shares, spatial_gap


@lru_cache(maxsize=8)
def _grid(h, w):
    ids = np.arange(h * w)
    y, x = np.divmod(ids, w)
    quad = (y >= h // 2) * 2 + (x >= w // 2)
    zones = (y // 4) * ((w + 3) // 4) + x // 4
    fixed = anchors(h, w)
    order = [quadrant_order(h, w, 1, t) for t in range(4)]
    return y, x, quad, zones, fixed, np.isin(ids, fixed), order


def reference(h, w, keep, cell):
    """Freeze the local window, global anchors and quadrant counts."""
    y, x, _, _, fixed, anchor_mask, order = _grid(h, w)
    cy, cx = divmod(cell, w)
    top = min(max(cy - 1, 0), h - 3)
    left = min(max(cx - 1, 0), w - 3)
    local = (top + np.arange(3)[:, None]) * w + left + np.arange(3)
    must = np.union1d(local, fixed)
    protected = ((abs(y - cy) <= 3) & (abs(x - cx) <= 3)) | anchor_mask
    free = keep - len(must)
    quota = np.full(4, free // 4)
    quota[(cell + np.arange(free % 4)) % 4] += 1
    base = np.concatenate(
        [must] + [seq[~protected[seq]][:n] for seq, n in zip(order, quota)]
    )
    if free < 0 or len(base) != keep:
        raise ValueError(
            "The grid cannot accommodate the protected positions and quotas."
        )
    return base, protected


@lru_cache(maxsize=128)
def exchanges(h, w, keep, cell):
    """Allow a remote replacement only within the same 4 by 4 cell and quadrant."""
    y, x, quad, zones, *_ = _grid(h, w)
    base, protected = reference(h, w, keep, cell)
    unavailable = protected.copy()
    unavailable[base] = True
    slots = np.repeat(np.flatnonzero(~protected[base]), 16)
    offsets = np.arange(len(slots)) % 16
    yy = y[base[slots]] // 4 * 4 + offsets // 4
    xx = x[base[slots]] // 4 * 4 + offsets % 4
    valid = (yy < h) & (xx < w)
    alt = (yy * w + xx)[valid]
    slots = slots[valid]
    ok = (quad[base[slots]] == quad[alt]) & ~unavailable[alt]
    return base, slots[ok], alt[ok], zones[base[slots[ok]]]


def relative(x, y):
    return 2 * np.abs(x - y) / np.maximum(x + y, 1e-30)


def _network_match(p, labels, base, ids, target, distances):
    weights = p[ids]
    weights /= weights.sum(1, keepdims=True)
    fixed = p[base] / p[base].sum()
    locked = [np.abs(shares(labels[row], fixed) - target).sum() / 2 for row in ids]
    square = (weights**2).sum(1)
    return (
        locked[1] - locked[0] >= 0.005
        and relative(*square) <= 0.10
        and np.ptp(weights.max(1)) <= 0.02
        and np.ptp(distances[ids].mean(1)) <= 0.015
    )


def paired_indices(scores, labels, shape, keep, cell, *, network=False):
    """Return low/high indices on a match, with a tighter-match flag in network mode."""
    h, w = shape
    base, slots, alt, zones = exchanges(h, w, keep, int(cell))
    sc = np.asarray(scores, dtype=float)
    p = softmax(sc)
    delta = np.abs(sc[base[slots]] - sc[alt])
    valid = (delta <= 0.1) & (labels[base[slots]] != labels[alt])
    if not valid.any():
        return None
    slots, alt, zones, delta = [a[valid] for a in (slots, alt, zones, delta)]
    src = base[slots]
    target = shares(labels, p)
    original = shares(labels[base], p[base])
    excess = original / original.sum() - target
    rank = (
        (p[src] + p[alt])
        * np.abs(excess[labels[src]] - excess[labels[alt]])
        / (0.025 + delta)
    )
    order = np.argsort(-rank, kind="stable")
    # Retain the highest-ranked exchange per cell, preserving slot order at ties.
    first = np.unique(zones[order], return_index=True)[1]
    selected = order[np.sort(first)[: keep // 8]]
    slots, src, alt = slots[selected], src[selected], alt[selected]
    lower = excess[labels[alt]] <= excess[labels[src]]
    diff = np.zeros((len(src), 16))
    diff[np.arange(len(src)), labels[alt]] = p[alt]
    diff[np.arange(len(src)), labels[src]] = -p[src]
    # Inspect nested prefixes, without computing any candidate value aggregates.
    changes = np.stack([lower, ~lower])[:, :, None] * diff
    mass = original + np.cumsum(changes, axis=1)
    sums = mass.sum(2)
    mix = 0.5 * np.abs(mass / sums[:, :, None] - target).sum(2)
    contrast = np.abs(mix[0] - mix[1])
    ok = np.flatnonzero((relative(*sums) <= 0.01) & (contrast >= 0.005))
    if network and ok.size:
        y, x = _grid(h, w)[:2]
        distances = np.hypot(y - cell // w, x - cell % w) / np.hypot(h - 1, w - 1)
    for end in ok[np.argsort(-contrast[ok], kind="stable")[:12]]:
        take = slice(0, end + 1)
        ids = np.stack([base, base])
        ids[(~lower[take]).astype(int), slots[take]] = alt[take]
        if mix[0, end] > mix[1, end]:
            ids = ids[::-1]
        if network and not _network_match(p, labels, base, ids, target, distances):
            continue
        gap_diff = relative(*(spatial_gap(row, h, w) for row in ids))
        if gap_diff <= 0.05:
            if network:
                tight = relative(*sums[:, end]) <= 0.001 and gap_diff <= 0.01
                return ids, tight
            return ids
    return None


def paired_errors(logits, values, cells, shape, keep):
    """Evaluate only eligible query-head pairs in the fixed-window comparison."""
    for head, (scores, v) in enumerate(zip(logits, values, strict=True)):
        labels = feature_groups(v)
        for j, cell in enumerate(cells):
            ids = paired_indices(scores[j], labels, shape, keep, cell)
            if ids is None:
                continue
            result = decompose(scores[j], v, labels, ids)
            for i, level in enumerate(("low", "high")):
                yield dict(
                    head=head,
                    query=j,
                    level=level,
                    **{k: z[i] for k, z in result.items()}
                )


def last_operation(q, k, v, shape, keep, *, motion=False):
    """Return four attention outputs [heads, positions, channels] before projection.

    Earlier operations stay dense. Unmatched rows retain the same reference sample.
    Only the value-only comparison keeps reference weights after exchanging values.
    """
    import torch

    h, w = shape
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 3 or q.size(1) != h * w:
        raise ValueError("The last operation requires aligned Q, K and V grids.")
    scale = q.shape[-1] ** -0.5
    base = np.stack([reference(h, w, keep, cell)[0] for cell in range(h * w)])
    result = {
        key: torch.empty_like(q) for key in ("low", "high", "value_low", "value_high")
    }
    eligible = np.zeros(q.shape[:2], dtype=bool)
    tight = np.zeros_like(eligible)
    dense = torch.empty_like(q)
    for head in range(q.size(0)):
        query, key, value = q[head], k[head], v[head]
        a, b = [t.detach().cpu().float().numpy() for t in (query, key)]
        scores = (
            (a * np.float32(scale)) @ b.T if motion else (a @ b.T) * np.float32(scale)
        )
        labels = feature_groups(value.detach().cpu().numpy())
        ids = np.stack([base, base])
        for cell, s in enumerate(scores):
            pair = paired_indices(s, labels, shape, keep, cell, network=True)
            if pair is not None:
                ids[:, cell], tight[head, cell] = pair
                eligible[head, cell] = True
        del scores
        for i in range(0, h * w, 256):
            rows = slice(i, i + 256)
            logits = (
                (query[rows] * scale) @ key.T
                if motion
                else (query[rows] @ key.T) * scale
            )
            dense[head, rows] = logits.softmax(1) @ value
            common = torch.as_tensor(base[rows], device=q.device)
            locked = logits.gather(1, common).softmax(1)
            for name, idx in zip(("low", "high"), ids):
                local = torch.as_tensor(idx[rows], device=q.device)
                weights = logits.gather(1, local).softmax(1)
                selected = value[local]
                for arm, wt in [(name, weights), ("value_" + name, locked)]:
                    result[arm][head, rows] = torch.bmm(wt[:, None], selected).squeeze(
                        1
                    )
    ref = dense.double()
    norm = ref.norm(dim=-1).clamp_min(1e-8)
    errors = {
        name: ((out.double() - ref).norm(dim=-1) / norm).cpu().numpy()
        for name, out in result.items()
    }
    stats = dict(
        eligible=int(eligible.sum()), tighter=int(tight.sum()), total=eligible.size
    )
    for name, mask, prefix in (
        ("joint", eligible, ""),
        ("values", eligible, "value_"),
        ("tighter_match", tight, ""),
    ):
        stats[name] = {
            side: float(errors[prefix + side][mask].mean()) if mask.any() else None
            for side in ("low", "high")
        }
    return result, stats
