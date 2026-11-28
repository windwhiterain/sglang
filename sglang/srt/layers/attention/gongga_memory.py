"""Validate gongga's declarative memory view and apply it to Triton metadata."""

import hashlib
import json
import os
import uuid
from array import array
from pathlib import Path

import torch


class MemoryCapacityError(ValueError):
    pass


def _get(item, name):
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _set(item, name, value):
    if isinstance(item, dict):
        item[name] = value
    else:
        setattr(item, name, value)


def _item_type(item):
    return _get(item, "type") or "message"


def _mark_text(value, start, end):
    if not isinstance(value, str):
        raise ValueError("gongga_seq currently requires textual content")
    leading = value[: len(value) - len(value.lstrip())]
    trailing = value[len(value.rstrip()) :]
    core = value[len(leading) : len(value) - len(trailing)]
    return leading + start + core + end + trailing


def _mark_content(item, start, end):
    content = _get(item, "content")
    if isinstance(content, str):
        _set(item, "content", _mark_text(content, start, end))
        return
    if not isinstance(content, list) or not content:
        raise ValueError("gongga_seq could not mark empty or non-textual content")
    textual = {"input_text", "output_text", "reasoning_text", "text"}
    for part in content:
        if _get(part, "type") not in textual:
            raise ValueError("gongga_seq rejects non-textual content parts")
    _set(content[0], "text", _mark_text(_get(content[0], "text"), start, ""))
    _set(content[-1], "text", _mark_text(_get(content[-1], "text"), "", end))


def _mark_item(item, index, nonce):
    start = f"__GONGGA_{nonce}_START_{index}__"
    end = f"__GONGGA_{nonce}_END_{index}__"
    kind = _item_type(item)
    if kind in {"message", "reasoning"}:
        _mark_content(item, start, end)
    elif kind in {"function_call", "custom_tool_call"}:
        name = _get(item, "name")
        arguments = _get(item, "arguments") if kind == "function_call" else _get(item, "input")
        if not isinstance(name, str) or not isinstance(arguments, str):
            raise ValueError(f"gongga_seq requires a textual {kind}")
        _set(item, "name", _mark_text(name, start, end))
    elif kind == "function_call_output":
        output = _get(item, "output")
        if isinstance(output, str):
            _set(item, "output", _mark_text(output, start, end))
        else:
            _set(item, "content", output)
            _mark_content(item, start, end)
    else:
        raise ValueError(f"gongga_seq is not implemented for item type {kind!r}")
    return start, end


def _function_span(clean, start, end):
    # The marked span is the call's name only; widen it to the whole rendered
    # call so a masked function_call hides its arguments too. Each template
    # wraps a call in its own tags: tool_call for some, MiniCPM5's function
    # element for others. The nearest opening before the name and the nearest
    # closing after it bound this call.
    for opening_tag, closing_tag in (
        ("<tool_call>", "</tool_call>"),
        ("<function", "</function>"),
    ):
        opening = clean.rfind(opening_tag, 0, start)
        closing = clean.find(closing_tag, end)
        if opening >= 0 and closing >= 0:
            return opening, closing + len(closing_tag)
    return start, end


def _parse_view(request):
    value = getattr(request, "gongga_memory", None)
    if not isinstance(value, dict):
        raise ValueError("gongga_memory must be an object")
    upto = value.get("upto_seq")
    generation = value.get("view_generation")
    masked = value.get("masked")
    if (
        not isinstance(upto, int)
        or upto < 0
        or not isinstance(generation, int)
        or generation < 0
        or not isinstance(masked, list)
    ):
        raise ValueError(
            "gongga_memory needs non-negative upto_seq/view_generation and a masked list"
        )
    ranges = []
    for block in masked:
        if not isinstance(block, dict):
            raise ValueError("every masked memory block must be an object")
        memory_id = block.get("memory_id")
        lo = block.get("start_seq")
        hi = block.get("end_seq")
        if (
            not isinstance(memory_id, str)
            or not isinstance(lo, int)
            or not isinstance(hi, int)
            or lo <= 0
            or hi < lo
            or hi > upto
        ):
            raise ValueError(f"invalid masked memory block {block!r}")
        ranges.append((memory_id, lo, hi))
    return upto, generation, ranges


def _view_directory():
    view_dir = os.environ.get("KVMASK_VIEW_DIR")
    if not view_dir:
        raise ValueError("KVMASK_VIEW_DIR is required for gongga_memory")
    return Path(view_dir)


_MASKS_HEADER = b"GGM1"
_MASKS_LIMIT = 1 << 16


def _tape_digest(token_ids):
    """The digest of a token prefix, so the masks stored for it can be trusted."""
    return hashlib.sha256(array("q", token_ids).tobytes()).digest()


_MASKS_BLOCK = 256


def _block_digests(token_ids, covered):
    """One digest per block of the prefix a stored table can be trusted over.

    A table belongs to a token prefix, but not to one digest of it: a tape grows
    at its end, and the tokens a request holds at the end of a stored prefix are
    its own closing marker rather than the ones the next turn puts there. One
    digest per block keeps every block the two tapes share, so a grown tape
    inherits its history instead of starting clean.
    """
    return [
        _tape_digest(token_ids[start : min(start + _MASKS_BLOCK, covered)]).hex()
        for start in range(0, covered, _MASKS_BLOCK)
    ]


def _view_key(drops):
    """One view named by exactly the spans it hides; the empty name is the clean view."""
    return ",".join(f"{low}-{high}" for low, high in sorted(drops))


def _rle(masks):
    """A masks array as (count, ordinal) runs, which a tape holds few of."""
    runs = []
    for ordinal in masks:
        if runs and runs[-1][1] == ordinal:
            runs[-1][0] += 1
        else:
            runs.append([1, ordinal])
    return runs


def _masks_path(view_dir, session):
    if not isinstance(session, str) or not session:
        raise ValueError(
            "gongga_memory requires the request to name its session (extra_key): "
            "the mask a position was keyed under is that session's own history, "
            "and two sessions must never read one another's"
        )
    return view_dir / f"{session}.masks"


def _load_masks(view_dir, session, token_ids):
    """This session's masks for a prefix of this tape: (views, masks, tail).

    A stored array belongs to the token prefix it was written for, so both its
    length and that prefix's digest must agree. Either one failing means the pairs
    really did change -- a cut, a clone, a different transcript under the same id
    -- and the array is dropped rather than extended over positions it never
    measured.
    """
    empty = ({}, array("H"), 0)
    path = _masks_path(view_dir, session)
    try:
        blob = path.read_bytes()
    except FileNotFoundError:
        return empty
    if not blob.startswith(_MASKS_HEADER):
        return empty
    end = blob.find(b"\n", len(_MASKS_HEADER))
    if end < 0:
        return empty
    try:
        header = json.loads(blob[len(_MASKS_HEADER) : end])
        masks = array("H")
        masks.frombytes(blob[end + 1 :])
        blocks = [str(digest) for digest in header["blocks"]]
        views = {str(key): int(value) for key, value in header["views"].items()}
        tail = int(header["tail"])
    except (ValueError, KeyError, TypeError, AttributeError):
        return empty
    if len(masks) > len(token_ids):
        return empty
    # Keep every block the two tapes really share. The tail of a stored prefix
    # is a turn's own closing marker, and appending the next turn moves it, so a
    # digest over the whole prefix failed on every request and the table was
    # rebuilt as the clean view each time.
    kept = 0
    for index, digest in enumerate(blocks):
        start = index * _MASKS_BLOCK
        stop = min(start + _MASKS_BLOCK, len(masks))
        if stop <= start or _tape_digest(token_ids[start:stop]).hex() != digest:
            break
        kept = stop
    if kept == 0:
        return empty
    if kept < len(masks):
        del masks[kept:]
    return views, masks, tail


def _store_masks(view_dir, session, token_ids, views, masks, tail):
    """Replace this session's masks with one covering ``token_ids[:len(masks)]``."""
    path = _masks_path(view_dir, session)
    header = {
        "blocks": _block_digests(token_ids, len(masks)),
        "tail": tail,
        "views": views,
    }
    blob = b"".join(
        (
            _MASKS_HEADER,
            json.dumps(header, separators=(",", ":")).encode(),
            b"\n",
            masks.tobytes(),
        )
    )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(blob)
    temporary.replace(path)


async def prepare_memory_view(request, processed_messages, tokenizer, render_again):
    if os.environ.get("KVMASK_MEMORY_RUNTIME") != "triton-eager":
        raise ValueError(
            "gongga_memory requires the Triton eager memory runtime; refusing an ordinary prompt"
        )
    upto, generation, masked_ranges = _parse_view(request)
    view_dir = _view_directory()
    items = request.input
    if not isinstance(items, list):
        raise ValueError("gongga_memory requires a list of seq-annotated input items")
    token_ids = processed_messages.prompt_ids
    if not isinstance(token_ids, list):
        raise ValueError("memory mapping requires engine token ids")
    # Language-only Responses keeps the rendered text empty and carries ids.
    prompt = processed_messages.prompt or tokenizer.decode(
        token_ids, skip_special_tokens=False
    )

    nonce = uuid.uuid4().hex
    marked_request = request.model_copy(deep=True)
    spans = {}
    markers = []
    for index, item in enumerate(marked_request.input):
        seq = _get(item, "gongga_seq")
        if seq is None:
            continue
        if not isinstance(seq, int) or seq <= 0 or seq > upto:
            raise ValueError(f"invalid gongga_seq {seq!r}")
        if seq in spans:
            raise ValueError(f"duplicate gongga_seq {seq}")
        start, end = _mark_item(item, index, nonce)
        markers.extend((start, end))
        spans[seq] = (start, end, _item_type(item))
    if not spans or max(spans) != upto:
        raise ValueError("gongga_memory requires every seq through upto_seq to be annotated")

    marked_result = await render_again(marked_request)
    marked_processed = marked_result[3]
    if not isinstance(marked_processed.prompt_ids, list):
        raise ValueError("memory mapping could not render marked engine token ids")
    marked_prompt = marked_processed.prompt or tokenizer.decode(
        marked_processed.prompt_ids, skip_special_tokens=False
    )
    clean = marked_prompt
    for marker in markers:
        clean = clean.replace(marker, "")
    if clean != prompt:
        shared = min(len(clean), len(prompt))
        index = next((i for i in range(shared) if clean[i] != prompt[i]), shared)
        raise ValueError(
            "memory markers changed the rendered prompt; refusing inferred seq positions: "
            f"index={index}, clean={clean[max(0, index - 60):index + 160]!r}, "
            f"original={prompt[max(0, index - 60):index + 160]!r}"
        )

    encoding = None
    mismatch = ""
    for add_special_tokens in (False, True):
        candidate = tokenizer(
            prompt,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
        )
        actual = list(candidate["input_ids"])
        if actual == list(token_ids):
            encoding = candidate
            break
        shared = min(len(actual), len(token_ids))
        index = next((i for i in range(shared) if actual[i] != token_ids[i]), shared)
        mismatch = (
            f"add_special_tokens={add_special_tokens}, lengths={len(actual)}/{len(token_ids)}, "
            f"first_difference={index}, actual={actual[max(0, index - 3):index + 4]}, "
            f"engine={list(token_ids)[max(0, index - 3):index + 4]}"
        )
    if encoding is None:
        raise ValueError(f"offset tokenization differs from the engine prompt: {mismatch}")
    offsets = encoding["offset_mapping"]
    # The marker set is identical for every seq, so counts and positions are
    # computed once here, not re-scanned over the whole tape per seq (the old
    # per-seq _adjust_positions was O(seq * markers * tape) -- ~27s on an 86k
    # tape even on a cache hit). Adjustment uses a prefix sum + bisect.
    import bisect
    marker_counts = {m: marked_prompt.count(m) for m in set(markers)}
    if any(c > 1 for c in marker_counts.values()):
        raise ValueError("memory marker rendering did not preserve every marker once")
    marker_pos = {
        m: marked_prompt.index(m) for m, c in marker_counts.items() if c == 1
    }
    ordered = sorted((p, len(m)) for m, p in marker_pos.items())
    pos_starts = [p for p, _ in ordered]
    size_prefix = [0]
    for _, size in ordered:
        size_prefix.append(size_prefix[-1] + size)

    def _adjust(position):
        return position - size_prefix[bisect.bisect_left(pos_starts, position)]

    # Non-special token char ranges are monotonic; a span is a bisect range, not
    # a per-seq linear scan of every offset.
    tok_lefts, tok_rights, tok_idx = [], [], []
    for index, (left, right) in enumerate(offsets):
        if left != right:
            tok_lefts.append(left)
            tok_rights.append(right)
            tok_idx.append(index)

    def _span(start, end):
        if end <= start:
            return None
        lo = bisect.bisect_right(tok_rights, start)
        hi = bisect.bisect_left(tok_lefts, end)
        if lo >= hi:
            return None
        return (tok_idx[lo], tok_idx[hi - 1] + 1)

    token_spans = {}
    landed = set()
    for seq, (start, end, kind) in spans.items():
        cs, ce = marker_counts.get(start, 0), marker_counts.get(end, 0)
        if (cs, ce) == (0, 0):
            continue
        if (cs, ce) != (1, 1):
            raise ValueError(
                "memory marker rendering kept only half of an item's marker pair"
            )
        landed.add(seq)
        start_char, end_char = _adjust(marker_pos[start]), _adjust(marker_pos[end])
        if kind in {"function_call", "custom_tool_call"}:
            start_char, end_char = _function_span(clean, start_char, end_char)
        span = _span(start_char, end_char)
        if span is not None:
            token_spans[seq] = span

    drops = set()
    blocks = []
    for memory_id, lo, hi in masked_ranges:
        block_drops = []
        for seq in range(lo, hi + 1):
            span = token_spans.get(seq)
            if span is None:
                if seq not in landed:
                    continue
                raise ValueError(f"masked seq {seq} has no proven token span in {memory_id}")
            block_drops.append(span)
            drops.add(span)
        blocks.append({"memory_id": memory_id, "drops": sorted(block_drops)})
    # A position is keyed by the mask it was generated under, and that pair never
    # changes once written: a mask declared later belongs to the tokens added after
    # it, so the covered prefix keeps its own masks and only the positions past it
    # are filled in. Deriving the whole array from this request's ranges (what the
    # key used to do) rewrote the keys of positions already hashed, and the radix
    # match died where the span began.
    session = getattr(request, "extra_key", None)
    views, masks, tail = _load_masks(view_dir, session, token_ids)
    if len(views) >= _MASKS_LIMIT - 1:
        # A session this long has outlived its view table; its pairs are re-keyed
        # from the clean view rather than refused.
        views, masks, tail = {}, array("H"), 0
    view_key = _view_key(drops)
    if view_key:
        ordinal = views.get(view_key)
        if ordinal is None:
            ordinal = len(views) + 1
            views[view_key] = ordinal
    else:
        ordinal = 0
    covered = len(masks)
    if covered < len(token_ids):
        # A tape covered for the first time is being computed now, under this
        # request's view. Filling it from the empty table's tail keyed every
        # position as the clean view, so the pair a key carries collapsed to the
        # token alone and two views became one. A position added to a tape that
        # already holds a table was generated under the tail, so it keeps that.
        fill = ordinal if covered == 0 else tail
        masks.extend(array("H", [fill]) * (len(token_ids) - covered))
    _store_masks(view_dir, session, token_ids, views, masks, ordinal)
    masked_tokens = sum(hi - lo for lo, hi in drops)
    unmasked_tokens = len(token_ids) - masked_tokens
    memory_tokens = [
        {
            "memory_id": block["memory_id"],
            "tokens": sum(hi - lo for lo, hi in set(block["drops"])),
        }
        for block in blocks
    ]
    unmasked_context = int(os.environ.get("KVMASK_UNMASKED_CONTEXT", "0"))
    requested_output = getattr(request, "max_output_tokens", None) or 0
    admission_debug = os.environ.get("KVMASK_ADMISSION_DEBUG")
    if admission_debug:
        per_seq = []
        for memory_id, lo, hi in masked_ranges:
            for seq in range(lo, hi + 1):
                per_seq.append({
                    "seq": seq,
                    "kind": spans.get(seq, (None, None, "?"))[2],
                    "landed": seq in landed,
                    "span": list(token_spans[seq]) if seq in token_spans else None,
                })
        record = {
            "kind": "admission",
            "upto": upto,
            "view_generation": generation,
            "tape": len(token_ids),
            "masked_ranges": [list(r) for r in masked_ranges],
            "ndrops": len(drops),
            "masked_tokens": masked_tokens,
            "unmasked_tokens": unmasked_tokens,
            "requested_output": requested_output,
            "unmasked_context": unmasked_context,
            "would_refuse": unmasked_context > 0
            and unmasked_tokens + requested_output > unmasked_context,
            "per_seq": per_seq,
        }
        with open(admission_debug, "a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    if unmasked_context > 0 and unmasked_tokens + requested_output > unmasked_context:
        raise MemoryCapacityError(
            f"unmasked input {unmasked_tokens} plus requested output {requested_output} "
            f"exceeds KVMASK_UNMASKED_CONTEXT={unmasked_context}"
        )

    # SPEC Memory Mask: the tape is append-only; a mask hides KV at attention
    # time and never rewrites it, so a prefix token's KV is invariant under later
    # mask/eviction/recall. gongga_prefill.key_tokens already keys every position
    # by its mask state, so the radix salt must be constant for the stable prefix
    # to cache. The old sha256(drops + previous_salt) chain made every request's
    # salt unique, namespacing the whole radix tree per request and forcing a full
    # re-prefill (#cached-token: 0). A constant salt restores prefix hits; the
    # per-token mask key separates views and extra_key still isolates sessions.
    cache_salt = None
    request.cache_salt = cache_salt
    request_id = f"kvmask-{uuid.uuid4().hex}"
    view = {
        "request_id": request_id,
        "upto_seq": upto,
        "view_generation": generation,
        "drops": sorted(drops),
        "blocks": blocks,
        "unmasked_tokens": unmasked_tokens,
        "memory_tokens": memory_tokens,
        "cache_salt": cache_salt,
        # The mask each position of this tape was generated under, as runs, and the
        # ordinal the positions this request generates will carry. The engine keys
        # every position by its own pair, so neither value may be re-derived from
        # this request's masked ranges.
        "masks": _rle(masks),
        "masks_tail": ordinal,
    }
    view_dir.mkdir(parents=True, exist_ok=True)
    temporary = view_dir / f".{request_id}.tmp"
    target = view_dir / f"{request_id}.json"
    temporary.write_text(json.dumps(view, separators=(",", ":")))
    temporary.replace(target)
    request.request_id = request_id
    request._gongga_view = view
    request._gongga_prompt_ids = token_ids
    return view


def apply_usage_view(request, usage):
    view = getattr(request, "_gongga_view", None)
    usage.gongga_unmasked_input_tokens = (
        view["unmasked_tokens"] if view is not None else usage.prompt_tokens
    )
    usage.gongga_memory_tokens = view["memory_tokens"] if view is not None else []


def _load_view(rid):
    if not isinstance(rid, str) or not rid.startswith("kvmask-"):
        return None
    path = _view_directory() / f"{rid}.json"
    if not path.is_file():
        raise RuntimeError(f"gongga memory view is missing for {rid}")
    return json.loads(path.read_text())


def _record_view(forward_batch, views, visible_lengths):
    stats_file = os.environ.get("KVMASK_STATS_FILE")
    if not stats_file:
        return
    event = {
        "kind": "mask_view",
        "mode": str(forward_batch.forward_mode),
        "requests": [
            {
                "request_id": rid,
                "upto_seq": view["upto_seq"],
                "view_generation": view["view_generation"],
                "visible_tokens": visible,
            }
            for rid, view, visible in zip(
                forward_batch.rids, views, visible_lengths, strict=True
            )
            if view is not None
        ],
    }
    with open(stats_file, "a") as stream:
        stream.write(json.dumps(event, separators=(",", ":")) + "\n")


def _decode_view(forward_batch, metadata, req_to_token, views):
    seq_lens = forward_batch.seq_lens_cpu
    if seq_lens is None:
        seq_lens = forward_batch.seq_lens.tolist()
    req_indices = forward_batch.req_pool_indices_cpu
    if req_indices is None:
        req_indices = forward_batch.req_pool_indices.tolist()
    indices = []
    visible_lengths = []
    offset = 0
    kv_indptr = torch.zeros(
        len(views) + 1,
        dtype=metadata.kv_indptr.dtype,
        device=metadata.kv_indptr.device,
    )
    for row, (req_index, seq_len, view) in enumerate(
        zip(req_indices, seq_lens, views, strict=True)
    ):
        seq_len = int(seq_len)
        keep = torch.ones(seq_len, dtype=torch.bool, device=req_to_token.device)
        if view is not None:
            for lo, hi in view["drops"]:
                if hi > seq_len:
                    raise RuntimeError(
                        f"memory drop [{lo}, {hi}) exceeds decode tape {seq_len} for {view['request_id']}"
                    )
                keep[lo:hi] = False
        logical = torch.arange(seq_len, device=req_to_token.device)[keep]
        indices.append(req_to_token[int(req_index), logical])
        visible = int(logical.numel())
        visible_lengths.append(visible)
        offset += visible
        kv_indptr[row + 1] = offset
    metadata.kv_indptr = kv_indptr
    metadata.kv_indices = torch.cat(indices)
    return visible_lengths


def _extend_view(forward_batch, metadata, views):
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    extend_lens = forward_batch.extend_seq_lens_cpu
    if prefix_lens is None or extend_lens is None:
        raise RuntimeError("gongga memory prefill requires CPU sequence lengths")
    masks = []
    visible_lengths = []
    mask_indptr = torch.zeros(
        len(views) + 1,
        dtype=torch.int64,
        device=forward_batch.seq_lens.device,
    )
    offset = 0
    for row, (prefix_len, extend_len, view) in enumerate(
        zip(prefix_lens, extend_lens, views, strict=True)
    ):
        prefix_len = int(prefix_len)
        extend_len = int(extend_len)
        seq_len = prefix_len + extend_len
        keep = torch.ones(seq_len, dtype=torch.bool, device=forward_batch.seq_lens.device)
        if view is not None:
            for lo, hi in view["drops"]:
                # A chunked prefill has not reached the later source spans yet.
                keep[max(lo, 0) : min(hi, seq_len)] = False
        query = torch.arange(
            prefix_len, seq_len, device=forward_batch.seq_lens.device
        )
        keys = torch.arange(seq_len, device=forward_batch.seq_lens.device)
        # One byte per (query, key), built in place: a bool tensor reinterpreted
        # as int8 is the same bytes, so the mask costs one allocation, not three.
        allowed = query[:, None] >= keys[None, :]
        allowed &= keep[None, :]
        masks.append(allowed.view(torch.int8).flatten())
        visible_lengths.append(int(keep.sum()))
        offset += extend_len * seq_len
        mask_indptr[row + 1] = offset
    metadata.custom_mask = torch.cat(masks)
    metadata.mask_indptr = mask_indptr
    return visible_lengths


def apply_memory_view(forward_batch, metadata, req_to_token):
    views = [_load_view(rid) for rid in (forward_batch.rids or [])]
    active = any(view is not None and view["drops"] for view in views)
    forward_batch.gongga_memory_active = active
    if not active:
        return None
    if forward_batch.forward_mode.is_decode_or_idle():
        if forward_batch.spec_info is not None:
            raise RuntimeError("gongga memory does not support speculative decode")
        visible_lengths = _decode_view(forward_batch, metadata, req_to_token, views)
        _record_view(forward_batch, views, visible_lengths)
        return torch.tensor(visible_lengths, dtype=torch.int64, device=req_to_token.device)
    if forward_batch.forward_mode.is_extend():
        visible_lengths = _extend_view(forward_batch, metadata, views)
        _record_view(forward_batch, views, visible_lengths)
        return None
    raise RuntimeError(f"gongga memory does not support {forward_batch.forward_mode}")
