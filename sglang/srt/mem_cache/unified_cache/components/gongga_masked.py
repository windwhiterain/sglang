"""Ledger figure for rows whose value is not backed one-to-one by pool rows.

A gongga memory view leaves every masked position pointing at the pool's
reserved sink, so a node's stored value is longer than the slots evicting that
node hands back. `reclaimable_value_len` is the one place that states this
figure: the evictable/protected ledgers, the eviction walk's progress, the
release path and the core's own sanity check all read it. Stating the masked
case there keeps those four in agreement by construction, which a correction
applied afterwards cannot do -- it would have to be undone by every path that
drops a node, including paths that never report the drop.

The switch is `SGLANG_GONGGA_MASKED_LEDGER=1`. Off, the figure is the stored
length and the cache behaves exactly as upstream does.
"""

import os

import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

_SWITCH = "SGLANG_GONGGA_MASKED_LEDGER"


def masked_aware_reclaimable(component, node, plain: int) -> int:
    """`plain` unless this node holds a masked row that the switch covers."""
    if os.environ.get(_SWITCH) != "1":
        return plain
    # Only the full-attention component carries a view's holes: the linear and
    # sliding-window components are never masked.
    if component.component_type != ComponentType.FULL:
        return plain
    value = node.component_data[component.component_type].value
    if value is None or value.numel() == 0:
        return plain
    backed = int(torch.count_nonzero(value))
    return plain if backed == value.numel() else backed
