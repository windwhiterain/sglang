"""View-selective HiCache loading for gongga's declarative memory."""

import json
import os

import torch

from sglang.srt.layers.attention.gongga_memory import _load_view


def host_selection(req, host):
    if req is None:
        return None
    view = _load_view(req.rid)
    if view is None or not view["drops"]:
        return None
    host_length = host if isinstance(host, int) else len(host)
    # A host span's position in the tape comes from the path that leads to it; a
    # caller that does not name one is the host-prefix case, which starts right
    # after the matched device prefix.
    start = getattr(req, "_gongga_host_start", None)
    if start is None:
        start = req.prefix_len
    end = start + host_length
    keep = torch.ones(host_length, dtype=torch.bool, device="cpu")
    for lo, hi in view["drops"]:
        lo = max(lo, start)
        hi = min(hi, end)
        if lo < hi:
            keep[lo - start : hi - start] = False
    if bool(keep.all()):
        return None
    return keep


def visible_host_token_count(req, host):
    keep = host_selection(req, host)
    host_length = host if isinstance(host, int) else len(host)
    return host_length if keep is None else int(keep.sum())


def sparse_prefix(keep, device_indices):
    # Slot zero is the allocator's reserved dummy. The request row keeps every
    # canonical position; only the visible positions own device storage.
    prefix = torch.zeros(
        len(keep), dtype=torch.int64, device=device_indices.device
    )
    device_keep = keep.to(device_indices.device)
    prefix[device_keep] = device_indices
    return prefix


def _emit(event):
    stats_file = os.environ.get("KVMASK_STATS_FILE")
    if stats_file:
        with open(stats_file, "a") as stream:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")


def record_load(req, host_indices, device_indices, keep=None):
    if req is None or not req.rid.startswith("kvmask-"):
        return
    start = req.prefix_len
    if keep is None:
        logical = list(range(start, start + len(host_indices)))
        host_only = []
    else:
        positions = list(range(start, start + len(host_indices)))
        logical = [position for position, visible in zip(positions, keep) if visible]
        host_only = [position for position, visible in zip(positions, keep) if not visible]
    _emit(
        {
            "kind": "load",
            "request_id": req.rid,
            "indices": logical,
            "dst_block_ids": device_indices.detach().cpu().tolist(),
        }
    )
    if host_only:
        _emit(
            {
                "kind": "mask_offload",
                "request_id": req.rid,
                "host_only_tokens": len(host_only),
                "freed": [{"index": position} for position in host_only],
            }
        )
