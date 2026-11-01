"""Top-k controls with the mapped query cell charged to the key budget."""

import torch


def anchored_indices(scores, own, keep, regions):
    """Choose equal quotas in region-major order, then restore the actual self score."""
    batch, heads, count, keys = scores.shape
    if keys % regions or not 0 < keep <= keys or keep % regions:
        raise ValueError(
            "Equal regional quotas require divisible key and budget counts."
        )
    own = own.view(1, 1, -1, 1).expand(batch, heads, count, 1)
    self_score = scores.gather(-1, own)
    scores.scatter_(-1, own, torch.inf)
    cells = scores.view(batch, heads, count, regions, keys // regions)
    logits, ids = cells.topk(keep // regions, sorted=False)
    ids.add_(torch.arange(regions, device=scores.device)[:, None] * (keys // regions))
    ids = ids.flatten(-2)
    return ids, torch.where(ids == own, self_score, logits.flatten(-2))


def matched_attention(q, key, value, query_grid, key_grid, keep, regional):
    """Compute regional or global top-k attention, using the original logits."""
    from representative_context.controls.topk import selected_attention

    h, w = query_grid
    kh, kw = key_grid
    keys = kh * kw
    if keep == keys:
        return torch.nn.functional.scaled_dot_product_attention(q, key, value)
    y = torch.arange(h, device=q.device) * kh // h
    x = torch.arange(w, device=q.device) * kw // w
    own = (y[:, None] * kw + x).flatten()
    if regional:
        from representative_context.layouts import region_order

        order = torch.as_tensor(region_order(kh, kw).ravel(), device=q.device)
        key, value = key.index_select(2, order), value.index_select(2, order)
        own = order.argsort()[own]
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    chunk = max(1, min(8192, (16 * 1024**2) // (q.size(1) * keys)))
    for start in range(0, h * w, chunk):
        row = slice(start, start + chunk)
        scores = (q[:, :, row] @ key.transpose(-1, -2)) * (q.size(-1) ** -0.5)
        indices, logits = anchored_indices(
            scores, own[row], keep, 32 if regional else 1
        )
        selected_attention(q, key, value, indices, logits, start, result)
    return result
