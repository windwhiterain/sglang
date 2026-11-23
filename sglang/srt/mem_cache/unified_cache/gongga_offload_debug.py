"""Tracing for the host write-back path, off unless asked for.

The memory-view offload checks read our own `mask_offload` events, which only
exist once a masked request has hit the host. That makes "nothing was written
back" and "something was written back but the masked request never matched it"
look identical, and they are different bugs. These three lines separate them:

  cache_init    what the controller believes the write policy is
  evict_leaf    per device-leaf eviction: was the leaf backed, and did the core
                hand back a BackupKV to execute
  build_backup  per node whose value is about to be written back: how many key
                positions it names, how many of them own a slot, which component

For a canonical (full-view) row `key_len == backed_len`. For a row that a
memory view masked, `backed_len < key_len`, and a backup that carries only the
backed positions cannot answer a request whose key names all of them -- which is
exactly the difference this trace exists to show.

Switch: SGLANG_GONGGA_OFFLOAD_DEBUG=1. Every line starts with `GG_OFFLOAD` so
one `grep GG_OFFLOAD <log>` collects them.

Scope: `build_backup` is evaluated where the figure is built, which is the
Python TreeCore (`Tree Core: UnifiedTreeCore`). A server on the Rust core keeps
that decision inside the extension, so only the two controller lines appear
there -- silence from `build_backup` on Rust is not evidence of anything.
"""

import os

import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

_SWITCH = "SGLANG_GONGGA_OFFLOAD_DEBUG"


def enabled() -> bool:
    return os.environ.get(_SWITCH) == "1"


def emit(tag: str, **fields) -> None:
    """One trace line, a no-op unless the switch is on."""
    if not enabled():
        return
    body = " ".join(f"{name}={value}" for name, value in fields.items())
    print(f"GG_OFFLOAD {tag} {body}", flush=True)


def node_backuped(core, node_id):
    """Whether the core already holds a host copy of this node, or None."""
    try:
        return core.node_by_id(node_id).backuped
    except Exception:  # noqa: BLE001 - a trace must never be what fails
        return None


def backed_len(node) -> int | None:
    """Positions in the node's full-attention value that actually own a slot."""
    try:
        value = node.component_data[ComponentType.FULL].value
    except Exception:  # noqa: BLE001 - a trace must never be what fails
        return None
    if value is None:
        return 0
    return int(torch.count_nonzero(value))
