"""Spatial reassignment of paired score columns and values at fixed query locations."""

import numpy as np
from scipy.special import softmax
from representative_context.controls.context_layout import construct
from .correlation import protected_permutation
from .cross_task import FRACTIONS, geometry, permutation
from .representativeness import feature_groups, discrepancy


def reassignments(logits, values, shape, keep, *, valid=None, block_offset=None):
    """Report the mean feature discrepancy and pooled relative error of each layout.

    Supply a stage/block offset for segmentation. Other models use the query-wise
    layout with a common set of padded keys. The dense output is invariant to a
    simultaneous permutation of scores and values.
    """
    h, w = shape
    valid = shape if valid is None else valid
    args = (h, w, *valid, keep)
    geom = geometry(*args)
    cells = geom["queries"]
    segmentation = block_offset is not None
    if segmentation:
        masks = {c: construct(h, keep, c, 42 + block_offset)[0][cells] for c in (1, 4)}
        seed = 20261022
    else:
        masks = {c: [ctx["candidates"][c] for ctx in geom["contexts"]] for c in (1, 4)}
        seed = 20261025
    p = softmax(np.asarray(logits, dtype=float), axis=-1)
    v = np.asarray(values, dtype=float)
    labels = [feature_groups(x) for x in v]
    dense = p @ v
    energy = max((dense**2).sum(), 1e-24)
    for fraction in FRACTIONS:
        for draw in (seed, seed + 1) if fraction else (seed,):
            sums = np.zeros((2, 3))
            for j, cell in enumerate(cells):
                mapping = (
                    protected_permutation(w, int(cell), fraction, draw + block_offset)[0]
                    if segmentation
                    else permutation(*args, j, fraction, draw)
                )
                for head, lab in enumerate(labels):
                    prob = p[head, j]
                    for i, c in enumerate((1, 4)):
                        selected = mapping[masks[c][j]]
                        weights = prob[selected]
                        sparse = (weights / weights.sum()) @ v[head, selected]
                        sums[i] += (
                            discrepancy(lab, prob, selected),
                            np.square(sparse - dense[head, j]).sum(),
                            weights.sum(),
                        )
            for layout, (mix, error, mass) in zip(("dispersed", "clustered"), sums):
                count = len(cells) * len(labels)
                yield dict(
                    fraction=fraction,
                    seed=draw,
                    layout=layout,
                    mix=mix / count,
                    error=np.sqrt(error / energy),
                    mass=mass / count,
                )
