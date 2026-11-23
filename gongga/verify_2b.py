#!/usr/bin/env python3
"""Two measurements on MiniCPM5-2B, both against a live server.

speed  one 24k-token prompt, 200 output tokens, streamed: TTFT and decode rate.
mask   full -> masked -> recalled on one tape: the fact is answerable, then not,
       then answerable again, and the usage report says how much was visible.

The masked arm judges the answer line only: greedy decoding on this model is not
stable enough to compare prose.
"""

import json
import os
import time
import urllib.request
from pathlib import Path

PORT = os.environ.get("KVMASK_VERIFY_PORT", "").strip()
if not PORT:
    PORT = Path("/home/whting/kv-mask/exp/2b-mask.port").read_text().strip()
MODEL = os.environ.get("KVMASK_VERIFY_MODEL", "minicpm5-2b")
MODE = os.environ.get("KVMASK_VERIFY_MODE", "speed")
BASE = "http://127.0.0.1:" + PORT


def post(path, payload, timeout=1800):
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-fake"},
    )
    return urllib.request.urlopen(request, timeout=timeout)


def streamed(payload):
    """Send one streaming request; return text, TTFT, decode seconds and usage."""
    started = time.time()
    first = last = None
    pieces = []
    usage = None
    with post("/v1/responses", payload) as response:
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
                usage = event.get("response", {}).get("usage")
    total = time.time() - started
    decode = (last - first) if first and last else 0.0
    return {
        "text": "".join(pieces),
        "ttft_seconds": round(first - started, 3) if first else None,
        "total_seconds": round(total, 3),
        "decode_seconds": round(decode, 3),
        "usage": usage,
    }


def rows(count, salt, offset=0, prefix="Sample"):
    """Rows the model can only answer about by reading the row."""
    return "".join(
        "%s %s-%03d: alloy-%d, mass %d.%d g\n"
        % (prefix, salt, index, (index % 12) + 1, ((index + offset) % 90) + 11, index % 10)
        for index in range(count)
    )


def item(seq, text):
    return {
        "type": "message",
        "role": "user",
        "gongga_seq": seq,
        "content": [{"type": "input_text", "text": text}],
    }


def speed():
    body = "".join(
        "%05d: The quick brown fox jumps over the lazy dog.\n" % index
        for index in range(1100)
    )
    payload = {
        "model": MODEL,
        "input": [item(1, body + "\nQuestion: which animal jumps? Answer in one word.")],
        "max_output_tokens": 200,
        "temperature": 0,
        "stream": True,
        "store": False,
    }
    out = streamed(payload)
    chars = len(out["text"])
    rate = round(chars / out["decode_seconds"], 1) if out["decode_seconds"] else None
    return {
        "scenario": "speed",
        "ttft_seconds": out["ttft_seconds"],
        "total_seconds": out["total_seconds"],
        "output_chars": chars,
        "decode_seconds": out["decode_seconds"],
        "decode_chars_per_second": rate,
        "usage": out["usage"],
        "answer_tail": out["text"][-80:],
    }


def mask():
    """Full, masked and recalled arms over one tape; the body holds the only fact."""
    salt = os.environ.get("KVMASK_VERIFY_TAG", "v2b")
    count = int(os.environ.get("KVMASK_VERIFY_ROWS", "1600"))
    middle = count // 2
    hidden = "Sample %s-%03d: alloy-7, mass 611.9 g\n" % (salt, middle)
    body = "Registry. Answer only with the mass.\n"
    body += rows(middle, salt)
    body += hidden
    body += rows(count - middle - 1, salt, offset=7, prefix="Later")
    question = "Question: what is the mass of Sample %s-%03d? Answer only with the number." % (
        salt,
        middle,
    )
    tape = [item(1, body), item(2, question)]
    arms = {}

    def ask(view, label):
        payload = {
            "model": MODEL,
            "input": tape,
            "max_output_tokens": 60,
            "temperature": 0,
            "stream": False,
            "store": False,
        }
        if view is not None:
            payload["gongga_memory"] = view
        with post("/v1/responses", payload) as response:
            data = json.loads(response.read())
        text = "".join(
            part.get("text", "")
            for output in data.get("output", [])
            for part in output.get("content", [])
        )
        arms[label] = {
            "answer_tail": text.strip()[-60:],
            "usage": data.get("usage"),
            "sees_fact": "611.9" in text,
        }

    ask(None, "full")
    ask(
        {
            "upto_seq": 2,
            "view_generation": 1,
            "masked": [{"memory_id": "mem:%s:1" % salt, "start_seq": 1, "end_seq": 1}],
        },
        "masked",
    )
    ask({"upto_seq": 2, "view_generation": 2, "masked": []}, "recalled")

    verdict = (
        arms["full"]["sees_fact"]
        and not arms["masked"]["sees_fact"]
        and arms["recalled"]["sees_fact"]
    )
    return {"scenario": "mask", "verdict": "PASS" if verdict else "FAIL", "arms": arms}


def main():
    report = speed() if MODE == "speed" else mask()
    print(json.dumps(report, indent=1))
    if report.get("verdict") == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
