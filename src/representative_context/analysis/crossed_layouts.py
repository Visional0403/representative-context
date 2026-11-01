"""Cross spatial layout with feature-group discrepancy under matched score constraints."""

from functools import lru_cache
from itertools import combinations
import math
import numpy as np
from scipy.special import softmax
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt

from .representativeness import feature_groups, decompose
from .matched_context import relative

# Number of candidates per spatial layout and query.
CANDIDATES = 1024


def query_cell(h, w, j):
    return int((j // 4 + 0.5) * h / 4) * w + int((j % 4 + 0.5) * w / 4)


def fixed(h, w, b, j):
    cell = query_cell(h, w, j)
    y, x = np.divmod(np.arange(h * w), w)
    qy, qx = divmod(cell, w)
    near = (abs(y - qy) <= 3) & (abs(x - qx) <= 3)
    local = np.flatnonzero((abs(y - qy) <= 1) & (abs(x - qx) <= 1))
    anchors = [
        0,
        w - 1,
        (h - 1) * w,
        h * w - 1,
        w // 2,
        (h - 1) * w + w // 2,
        h // 2 * w,
        h // 2 * w + w - 1,
    ]
    base = np.union1d(local, anchors)
    assert len(local) == 9 and len(base) == 17
    ban = near.copy()
    ban[anchors] = True
    quad = 2 * (y >= h // 2) + (x >= w // 2)
    slots = b - len(base)
    quota = np.full(4, slots // 4, dtype=np.int64)
    quota[(np.arange(slots % 4) + cell) % 4] += 1
    return cell, base, ban, quad, quota


def partition(h, w, b, j, seed):
    cell, base, ban, quad, quota = fixed(h, w, b, j)
    rng = np.random.default_rng([seed, h, w, b, j, 71])
    m = 8 if b * 4 > h * w else 4
    groups = []
    common = [*base]
    tiles = np.full(h * w, -1, dtype="int32")
    for k in range(4):
        num = quota[k] // m
        ya, yb = (0, h // 2) if k < 2 else (h // 2, h)
        xa, xb = (0, w // 2) if k % 2 == 0 else (w // 2, w)
        # Maximum allowed even cell side meeting this quadrant's complete tile count.
        for size in [4] if m == 8 else [16, 12, 10, 8, 6, 4]:
            gy, gx = (yb - ya) // size, (xb - xa) // size
            if not gy or not gx:
                continue
            yy = ya + (yb - ya - gy * size) // 2 + np.arange(gy) * size
            xx = xa + (xb - xa - gx * size) // 2 + np.arange(gx) * size
            ori = (yy[:, None] * w + xx).ravel()
            pts = (
                ori[:, None] + (np.arange(size)[:, None] * w + np.arange(size)).ravel()
            )
            good = ~ban[pts].any(1)
            keep = np.flatnonzero(good)
            if len(keep) >= num or size == 4:
                break
        # Reserve enough valid locations outside the variable tiles for the identical tail.
        nfree = int(((quad == k) & ~ban).sum())
        max_tiles = (nfree - int(quota[k])) // (size * size - m)
        if max_tiles < 0:
            raise ValueError("Insufficient eligible remote positions.")
        keep = np.sort(rng.permutation(keep)[: min(num, max_tiles)])
        for ii in keep:
            ids = pts[ii]
            assert (tiles[ids] == -1).all() and (quad[ids] == k).all()
            tiles[ids] = len(groups)
            groups.append((int(ori[ii]), size, k))
        remain = int(quota[k] - m * len(keep))
        avail = np.flatnonzero((quad == k) & ~ban & (tiles < 0))
        assert len(avail) >= remain, (h, w, b, j, k, remain, len(avail))
        common.extend(rng.permutation(avail)[:remain])
    assert len(common) + m * len(groups) == b
    return np.array(common, dtype="int32"), groups, m


def options(w, s, m):
    # Dispersed points are sampled one per quadrant of the tile, disallowing grid neighbours.
    if m == 8:
        assert s == 4
        y, x = np.divmod(np.arange(16), 4)
        d = np.array([(y * w + x)[(y + x) % 2 == c] for c in (0, 1)])
        squares = [o + np.array([0, 1, w, w + 1]) for o in (0, 2, 2 * w, 2 * w + 2)]
        c = np.array(
            [np.r_[squares[i], squares[j]] for i, j in combinations(range(4), 2)]
        )
    else:
        assert m == 4
        c = np.array(
            [
                (i * w + j) + np.array([0, 1, w, w + 1])
                for i in range(s - 1)
                for j in range(s - 1)
            ]
        )
        d = None
    return d, c


def candidate_bank(h, w, b, j, seed):
    common, groups, m = partition(h, w, b, j, seed)
    rng = np.random.default_rng([seed, h, w, b, j, 151])
    arr = np.empty((2 * CANDIDATES, b), dtype=np.int32)
    arr[:, : len(common)] = common[None, :]
    area = arr[:, len(common) :].reshape(2 * CANDIDATES, len(groups), m)
    for size in sorted(set(u[1] for u in groups)):
        ix = np.array([n for n, (_, s, _) in enumerate(groups) if s == size])
        org = np.array([groups[n][0] for n in ix])
        opts, cluster = options(w, size, m)
        if m == 4:
            hh = size // 2
            by = np.array([0, 0, hh, hh])
            bx = np.array([0, hh, 0, hh])
            count = CANDIDATES * len(ix)
            y = rng.integers(0, hh, size=(count, 4)) + by
            x = rng.integers(0, hh, size=(count, 4)) + bx
            while True:
                invalid = (
                    ((y[:, 0] == y[:, 1]) & (x[:, 0] + 1 == x[:, 1]))
                    | ((y[:, 2] == y[:, 3]) & (x[:, 2] + 1 == x[:, 3]))
                    | ((x[:, 0] == x[:, 2]) & (y[:, 0] + 1 == y[:, 2]))
                    | ((x[:, 1] == x[:, 3]) & (y[:, 1] + 1 == y[:, 3]))
                )
                if not invalid.any():
                    break
                n = int(invalid.sum())
                y[invalid] = rng.integers(0, hh, size=(n, 4)) + by
                x[invalid] = rng.integers(0, hh, size=(n, 4)) + bx
            a = (y * w + x).reshape(CANDIDATES, len(ix), 4)
        else:
            a = opts[rng.integers(0, len(opts), size=(CANDIDATES, len(ix)))]
        c = cluster[rng.integers(0, len(cluster), size=(CANDIDATES, len(ix)))]
        area[:CANDIDATES, ix] = org[None, :, None] + a
        area[CANDIDATES:, ix] = org[None, :, None] + c
    return arr


def geometry_metrics(ids, h, w, j):
    cell = query_cell(h, w, j)
    keep = np.zeros(h * w, bool)
    keep[ids] = True
    miss = distance_transform_edt(~keep.reshape(h, w)).mean()
    keep[ids[:17]] = False
    m = keep.reshape(h, w)
    edges = int((m[:, 1:] & m[:, :-1]).sum() + (m[1:] & m[:-1]).sum())
    y, x = np.divmod(ids, w)
    radius = np.hypot(y - cell // w, x - cell % w).mean() / math.hypot(h - 1, w - 1)
    return np.array([miss, edges / (len(ids) - 17), radius])


def nuisance(sc, p, bank):
    weights = p[bank]
    mass = weights.sum(1)
    assert np.min(mass) > 0
    conc = np.einsum("ij,ij->i", weights, weights) / mass**2
    peak = weights.max(1) / mass
    logits = sc[bank]
    mlog = logits.mean(1)
    sd = np.sqrt(
        np.maximum(0, np.einsum("ij,ij->i", logits, logits) / bank.shape[1] - mlog**2)
    )
    vec = np.column_stack(
        [np.log(mass) / 0.01, np.log(conc) / 0.10, peak / 0.02, mlog / 0.1, sd / 0.12]
    )
    return weights, mass, conc, peak, mlog, vec


def exposures(lab, p, bank, weights, mass):
    goal = np.bincount(lab, weights=p, minlength=16)
    # Aggregate with one bincount over a disjoint set of 16 bins for every candidate.
    idx = lab[bank] + (np.arange(len(bank), dtype="int32") * 16)[:, None]
    sel = np.bincount(
        idx.ravel(), weights=weights.ravel(), minlength=16 * len(bank)
    ).reshape(-1, 16)
    return 0.5 * np.abs(sel / mass[:, None] - goal).sum(1)


def neighbours(ids1, ids2, x, k):
    if not len(ids1) or not len(ids2):
        return np.empty(0, "int32"), np.empty(0, "int32")
    d, j = cKDTree(x[ids2]).query(x[ids1], k=min(k, len(ids2)), p=2, workers=1)
    return np.repeat(ids1, j.size // len(ids1)), ids2[j.ravel()]


def levels(t, median, vec, geom):
    # Pair comparable values of tv across geometries first. Use proximity, never an output.
    x = np.column_stack([vec, t / 0.005])
    choices = []
    for chosen in (t <= median, t > median):
        a, c = neighbours(
            np.flatnonzero(chosen[:CANDIDATES]),
            CANDIDATES + np.flatnonzero(chosen[CANDIDATES:]),
            x,
            5,
        )
        if len(a):
            ok = (abs(t[a] - t[c]) <= 0.005) & (
                np.abs(vec[a, :4] - vec[c, :4]).max(1) <= 1.0009
            )
            ok &= (geom[c, 1] - geom[a, 1] >= 0.30) & (
                geom[c, 0] >= geom[a, 0] * 2.05 / 1.95
            )
            a, c = a[ok], c[ok]
        choices.append((a, c))
    return choices


def forced_diffs(stats, idx):
    x = stats[idx]
    return relative(x.max(1), x.min(1))


def match_quartet(sc, lab, bank, geom):
    """Select dispersed low/high and clustered low/high discrepancies without using error."""
    p = softmax(np.asarray(sc, dtype=float))
    weights, mass, conc, peak, mlog, vec = nuisance(
        np.asarray(sc, dtype=float), p, bank
    )
    t = exposures(lab, p, bank, weights, mass)
    med = float(np.median(t))
    if t.max() - t.min() < 0.005:
        return None
    (a, c), (b, d) = levels(t, med, vec, geom)
    if not (len(a) and len(b)):
        return None
    l = np.hstack([a, b])
    r = np.hstack([c, d])
    g1, g2 = geom[l, :2], geom[r, :2]
    x = np.column_stack(
        [
            0.5 * (vec[l] + vec[r]),
            np.log(g1[:, 0]) / 0.05,
            np.log(g2[:, 0]) / 0.05,
            g1[:, 1] / 0.10,
            g2[:, 1] / 0.10,
        ]
    )
    u, v = neighbours(np.arange(len(a)), len(a) + np.arange(len(b)), x, 6)
    v = v - len(a)
    # A, B, C, D in that order.
    ids = np.column_stack((a[u], b[v], c[u], d[v]))
    ta, tb, tc, td = t[ids].T
    sep = np.minimum(tb, td) - np.maximum(ta, tc)
    imbalance = np.maximum(abs(ta - tc), abs(tb - td))
    ok = (sep >= 0.005) & (imbalance <= 0.2 * sep) & (imbalance <= 0.005)
    if not ok.any():
        return None
    ids = ids[ok]
    imbalance_ratio = imbalance[ok] / np.minimum(0.005, 0.2 * sep[ok])
    mgap = forced_diffs(mass, ids)
    cgap = forced_diffs(conc, ids)
    pgap = np.ptp(peak[ids], axis=1)
    lgap = np.ptp(mlog[ids], axis=1)
    ok = (mgap <= 0.01) & (cgap <= 0.1) & (pgap <= 0.02) & (lgap <= 0.1)
    if not ok.any():
        return None
    rank = (
        (mgap / 0.01) ** 2
        + (cgap / 0.10) ** 2
        + (pgap / 0.02) ** 2
        + (lgap / 0.1) ** 2
        + imbalance_ratio**2
    )
    ids = ids[ok]
    rank = rank[ok]
    gaps = geom[ids, 0]
    adjs = geom[ids, 1]
    rads = geom[ids, 2]
    sgmin = gaps[:, 2:].min(1)
    dgmax = gaps[:, :2].max(1)
    sep = (sgmin - dgmax) * 2 / (sgmin + dgmax)
    ase = adjs[:, 2:].min(1) - adjs[:, :2].max(1)
    wg = np.maximum(relative(gaps[:, 0], gaps[:, 1]), relative(gaps[:, 2], gaps[:, 3]))
    wa = np.maximum(abs(adjs[:, 0] - adjs[:, 1]), abs(adjs[:, 2] - adjs[:, 3]))
    wr = np.ptp(rads, axis=1)
    ok = (sep >= 0.05) & (ase >= 0.30) & (wg <= 0.05) & (wa <= 0.10) & (wr <= 0.02)
    if not ok.any():
        return None
    rank += (wg / 0.05) ** 2 + (wa / 0.1) ** 2 + (wr / 0.02) ** 2
    rk = np.flatnonzero(ok)
    rk = rk[np.argsort(rank[rk], kind="stable")[:512]]
    for ix in rk:
        group = ids[ix]
        scores = np.sort(sc[bank[group]], axis=1)
        wasser = max(
            np.mean(abs(scores[i] - scores[j])) for i, j in combinations(range(4), 2)
        )
        if wasser > 0.10:
            continue
        selected = bank[group]
        return selected
    return None


@lru_cache(maxsize=16)
def quartet_bank(h, w, keep, query, seed):
    """Reuse the same spatial candidates across heads and inputs of identical shape."""
    bank = candidate_bank(h, w, keep, query, seed)
    geometry = np.array([geometry_metrics(ids, h, w, query) for ids in bank])
    return bank, geometry


def crossed_errors(scores, values, shape, keep, seed=42):
    """Each complete quartet yields four rows in the A, B, C, D order."""
    if scores.shape[1] != 16 or tuple(shape) + (keep,) not in (
        (55, 128, 1760),
        *((side, side, b) for side in (32, 64) for b in (64, 128, 256, 512)),
    ):
        raise ValueError(
            "Use the sixteen query sites and the segmentation or flow budgets."
        )
    labels = [feature_groups(v) for v in values]
    for j in range(16):
        bank, geom = quartet_bank(*shape, keep, j, seed)
        for head, lab in enumerate(labels):
            sc = scores[head, j]
            ids = match_quartet(sc, lab, bank, geom)
            if ids is None:
                continue
            terms = decompose(sc, values[head], lab, ids)
            for t, arm in enumerate("ABCD"):
                yield dict(
                    head=head,
                    query=j,
                    arm=arm,
                    **{key: v[t] for key, v in terms.items()}
                )
