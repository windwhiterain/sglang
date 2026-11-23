#!/usr/bin/env python3
"""Decode and prefill rates on a live MiniCPM5-2B endpoint, in tokens.

One streaming request per prompt size. The decode rate is the server's own
completion_tokens divided by the time between the first and the last delta, so
it is a token count and not a character count.
"""

import json
import os
import time
import urllib.request
from pathlib import Path

PORT = os.environ.get("KVMASK_VERIFY_PORT", "").strip()
if not PORT:
    PORT = Path("/home/whting/kv-mask/exp/2b-fast.port").read_text().strip()
MODEL = os.environ.get("KVMASK_VERIFY_MODEL", "minicpm5-2b")
SIZES = [int(part) for part in os.environ.get("KVMASK_BENCH_ROWS", "40,300,1700").split(",")]
MAX_OUT = int(os.environ.get("KVMASK_BENCH_MAX_OUT", "128"))
LINE = "The quick brown fox jumps over the lazy dog near the river bank at noon.\n"


def body(rows):
    return "".join("%05d: %s" % (index, LINE) for index in range(rows)) + (
        "\nQuestion: which animal jumps? Answer in one word."
    )


def one(rows):
    payload = {
        "model": MODEL,
        "input": [{"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": body(rows)}]}],
        "max_output_tokens": MAX_OUT,
        "temperature": 0,
        "stream": True,
        "store": False,
    }
    request = urllib.request.Request(
        "http://127.0.0.1:%s/v1/responses" % PORT,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-fake"},
    )
    started = time.time()
    first = last = None
    usage = None
    pieces = []
    with urllib.request.urlopen(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            kind = event.get("type", "")
            if kind.endswith("_text.delta"):
                now = time.time()
                if first is None:
                    first = now
                last = now
                pieces.append(event.get("delta", ""))
            elif kind == "response.completed":
                usage = event.get("response", {}).get("usage") or {}
    total = time.time() - started
    ttft = (first - started) if first else None
    decode = (last - first) if first and last else 0.0
    prompt_tokens = (usage or {}).get("input_tokens")
    output_tokens = (usage or {}).get("output_tokens")
    return {
        "rows": rows,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "ttft_seconds": round(ttft, 3) if ttft else None,
        "total_seconds": round(total, 3),
        "decode_seconds": round(decode, 3),
        "prefill_tokens_per_second": (
            round(prompt_tokens / ttft, 1) if prompt_tokens and ttft else None
        ),
        "decode_tokens_per_second": (
            round(output_tokens / decode, 2) if output_tokens and decode else None
        ),
        "visible_input_tokens": (usage or {}).get("gongga_unmasked_input_tokens"),
        "answer_tail": "".join(pieces).strip()[-60:],
    }


def main():
    print(json.dumps([one(rows) for rows in SIZES], indent=1))


if __name__ == "__main__":
    main()
