"""Sparse extend allocation for gongga's declarative memory views.

A view masks spans of the canonical tape. Only full-attention KV is masked: the
linear and sliding-window layers read the whole tape, so the forward still
covers every token. What a masked position must not do is own a device slot, so
this module allocates slots for the visible positions only and scatters them
back into a full-length slot vector whose masked entries carry slot zero, the
pool's reserved sink. Logical positions are untouched: the request row keeps
every position, and the attention mask is what keeps the sink out of the view.

Every import of another gongga module is deferred: `allocation.py` imports this
module while the server is still wiring its cache, and the memory runtime pulls
in far more than that point can afford.
"""

import torch
from array import array

MASKED_KEY_BASE = 1 << 40


def _drops(req):
    """This request's masked spans, read once per request.

    Admission asks for them on every pass and the chunk grid asks again for
    every extend, so the answer is kept on the request: a request's view never
    changes, and re-reading the file inside a per-step loop would turn an O(1)
    check into a disk read.
    """
    view = _view(req)
    drops = None if view is None else (view["drops"] or None)
    req.gongga_view_drops = drops or []
    return drops


def _view(req):
    """This request's view, read once however many times a step asks for it."""
    cached = getattr(req, "gongga_view_record", None)
    if cached is not None:
        return cached
    from sglang.srt.layers.attention.gongga_memory import _load_view

    req.gongga_view_record = _load_view(req.rid)
    return req.gongga_view_record


def _masks(req):
    """The mask each position of this request's tape was generated under, or None.

    A position already in the tape keeps the ordinal it was recorded with, so a
    mask declared later cannot move it; the request only fills in the positions it
    adds itself.
    """
    cached = getattr(req, "gongga_token_masks", None)
    if cached is not None:
        return cached or None
    view = _view(req)
    runs = view.get("masks") if view else None
    if not runs:
        req.gongga_token_masks = []
        return None
    masks = array("H")
    for count, ordinal in runs:
        masks.extend(array("H", [ordinal]) * count)
    req.gongga_token_masks = masks
    req.gongga_token_tail = int(view.get("masks_tail", 0) or 0)
    return masks


def _emit(event):
    from sglang.srt.layers.attention.gongga_offload import _emit as emit

    emit(event)


def dropped_between(req, start, end):
    """Count the positions in ``[start, end)`` this request's view masks."""
    drops = _drops(req)
    if drops is None or end <= start:
        return 0
    dropped = 0
    for low, high in drops:
        low = max(low, start)
        high = min(high, end)
        if low < high:
            dropped += high - low
    return dropped


def visible_extend_len(req, start, length):
    """The extend's token count minus the positions the view masks."""
    if length <= 0:
        return 0
    return length - dropped_between(req, start, start + length)


def extend_keep(req):
    """Visibility of one request's extend span, or None when nothing is masked."""
    drops = _drops(req)
    if drops is None:
        return None
    start = req.prefix_len
    end = req.extend_end
    if end <= start:
        return None
    keep = torch.ones(end - start, dtype=torch.bool)
    for low, high in drops:
        low = max(low, start)
        high = min(high, end)
        if low < high:
            keep[low - start : high - start] = False
    if bool(keep.all()):
        return None
    return keep


def sparse_extend_keeps(batch, page_size):
    """Per-request keep masks for this extend, or None when none is sparse.

    A page is the allocator's unit: a coarse page can only be kept whole, so a
    partially visible one would stay resident. This build handles the per-token
    pool and reports the other case rather than silently allocating the masked
    positions.
    """
    keeps = []
    sparse = False
    for req in batch.reqs:
        keep = extend_keep(req)
        keeps.append(keep)
        sparse = sparse or keep is not None
    if not sparse:
        return None
    if page_size != 1:
        _emit({"kind": "sparse_extend_unsupported", "page_size": int(page_size)})
        return None
    return keeps


def key_tokens(req, token_ids):
    """Token ids with the masked positions marked, so a cache key is the view.

    A masked position keeps its own token. The linear and sliding-window layers
    read the whole tape, so the KV after a masked span does depend on what the
    span held; two requests may share a prefix only where both the tokens and
    the mask agree, which is exactly what a cache hit requires. A masked token
    is offset out of the token-id space, so an encoded position can never equal
    a real token and a full view can never match a masked one.
    """
    import numpy as np

    if isinstance(token_ids, array):
        marks = np.frombuffer(token_ids, dtype=np.int64).copy()
    else:
        marks = np.asarray(token_ids, dtype=np.int64).copy()
    if len(marks) == 0:
        return token_ids
    # The pair, as the request states it: a token's key is the token with the mask
    # it was generated under. Nothing here derives a mask from a range, which is
    # what used to rewrite the keys of positions already hashed.
    carried = _masks(req)
    if carried is not None:
        # The array covers the tape the request was prepared for. The positions past
        # it are the ones this request generates, and they were generated under its
        # own decode mask, so they carry that and not a clean view: a fallback here
        # would key a finished turn's insert differently from the next prefill.
        masks = np.full(
            len(marks),
            int(getattr(req, "gongga_token_tail", 0) or 0),
            dtype=np.int64,
        )
        covered = min(len(carried), len(marks))
        if covered:
            masks[:covered] = np.asarray(carried, dtype=np.int64)[:covered]
        paired = (marks << 20) ^ (masks * MASKED_KEY_BASE)
        encoded = array("q")
        encoded.frombytes(paired.tobytes())
        return encoded
    drops = _drops(req)
    if drops is None:
        return token_ids
    for low, high in drops:
        low = max(low, 0)
        high = min(high, len(marks))
        if low < high:
            marks[low:high] += MASKED_KEY_BASE
    encoded = array("q")
    encoded.frombytes(marks.tobytes())
    return encoded


def mark_sparse_row(req):
    """A row carrying slot zero is not a canonical tape, so it stays out of the tree."""
    if req.kv is not None:
        req.kv.memory_sparse_row = True
    req.skip_radix_cache_insert = True


def visible_slot_count(keeps, extend_lens):
    """How many slots one extend allocates, given its per-request keep masks.

    An unmasked request in the same batch owns every position, a masked one
    only its visible positions. The allocation and the scatter must agree on
    this count, so both read it from here.
    """
    return sum(
        int(length) if keep is None else int(keep.sum())
        for keep, length in zip(keeps, extend_lens)
    )


def scatter_sparse_extend(allocated, keeps, extend_lens):
    """Expand a visible-only allocation into a full-length slot vector.

    ``allocated`` may be empty: an extend whose positions are all masked owns
    no slot, and its row is then the pool's sink throughout.
    """
    total = sum(int(length) for length in extend_lens)
    device = allocated.device
    out = torch.zeros(total, dtype=allocated.dtype, device=device)
    offset = 0
    source = 0
    for keep, length in zip(keeps, extend_lens):
        length = int(length)
        segment = out[offset : offset + length]
        if keep is None:
            segment.copy_(allocated[source : source + length])
            source += length
        else:
            visible = int(keep.sum())
            segment[keep.to(device)] = allocated[source : source + visible]
            source += visible
        offset += length
    return out
