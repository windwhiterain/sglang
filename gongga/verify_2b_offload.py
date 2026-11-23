#!/usr/bin/env python3
"""The two sides of offload, judged apart.

A masked row carries a mask-aware key, so it can never match a canonical row's
host copy: only that row's own eviction, and then its own host copy, can ever
produce a masked host hit. The write-back side therefore reads the GG_OFFLOAD
trace (SGLANG_GONGGA_OFFLOAD_DEBUG=1) -- a build_backup whose backed_len is
below its key_len is a row with holes on its way to host -- and the hit side
reads the mask_offload events the loader emits.

The scenario keeps writing distinct pressure prompts until one masked row is
evicted, because eviction stops as soon as the request in flight is satisfied
and the canonical chain satisfies it first.
"""

import json
import os
import re
import time
import urllib.request
from pathlib import Path

PORT = os.environ.get("KVMASK_VERIFY_PORT", "").strip()
if not PORT:
    PORT = Path("/home/whting/kv-mask/exp/2b-mask.port").read_text().strip()
MODEL = os.environ.get("KVMASK_VERIFY_MODEL", "minicpm5-2b")
LOG = Path(os.environ.get("KVMASK_SGLANG_LOG", "/home/whting/kv-mask/exp/2b-mask.log"))
STATS = Path(os.environ.get("KVMASK_VERIFY_STATS", "/home/whting/kv-mask/exp/2b-mask-stats.jsonl"))
REPORT = Path(os.environ.get("KVMASK_OFFLOAD_REPORT", "/home/whting/kv-mask/exp/verify_2b_offload.json"))
ROWS = int(os.environ.get("KVMASK_VERIFY_ROWS", "300"))
PRESSURE_ROWS = int(os.environ.get("KVMASK_PRESSURE_ROWS", "330"))
PRESSURE_ROUNDS = int(os.environ.get("KVMASK_PRESSURE_ROUNDS", "4"))
FACT = "611.9"
BUILD = re.compile(r"GG_OFFLOAD build_backup node_id=(\d+) key_len=(\d+) backed_len=(\d+)")


def post(payload, timeout=1800):
    request = urllib.request.Request(
        "http://127.0.0.1:%s/v1/responses" % PORT,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-fake"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def text_of(data):
    return "".join(
        part.get("text", "")
        for item in data.get("output", [])
        for part in item.get("content", [])
    )


def rows(count, salt, offset=0, prefix="Sample"):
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


def marks():
    return {"log": LOG.stat().st_size if LOG.exists() else 0,
            "stats": STATS.stat().st_size if STATS.exists() else 0}


def since(mark):
    """The GG_OFFLOAD and mask_offload lines written after `mark`."""
    builds = []
    if LOG.exists():
        with LOG.open(errors="replace") as stream:
            stream.seek(mark["log"])
            for line in stream:
                found = BUILD.search(line)
                if found:
                    builds.append({"node_id": int(found.group(1)),
                                   "key_len": int(found.group(2)),
                                   "backed_len": int(found.group(3))})
    events = []
    if STATS.exists():
        with STATS.open(errors="replace") as stream:
            stream.seek(mark["stats"])
            for line in stream:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
    return builds, events


def arm(label, tape, view):
    mark = marks()
    payload = {"model": MODEL, "input": tape, "max_output_tokens": 200,
               "temperature": 0, "stream": False, "store": False}
    if view is not None:
        payload["gongga_memory"] = view
    started = time.time()
    data = post(payload)
    text = text_of(data)
    builds, events = since(mark)
    return {
        "label": label,
        "seconds": round(time.time() - started, 2),
        "answer_tail": text.strip()[-60:],
        "sees_fact": FACT in text,
        "input_tokens": (data.get("usage") or {}).get("input_tokens"),
        "masked_rows_to_host": [b for b in builds if b["backed_len"] < b["key_len"]],
        "backups": builds,
        "mask_offload": [e for e in events if e.get("kind") == "mask_offload"],
        "loads": [e for e in events if e.get("kind") == "load"],
    }


def pressure(rounds):
    """Distinct prompts until one row with holes is evicted, or the rounds run out."""
    seen = []
    for index in range(rounds):
        salt = "pressure%d" % index
        body = "Filler %s. Answer only with the number.\n" % salt + rows(PRESSURE_ROWS, salt, offset=index)
        tape = [{"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": body}]}]
        result = arm("pressure%d" % index, tape, None)
        seen.append(result)
        if result["masked_rows_to_host"]:
            break
    return seen


def main():
    tag = os.environ.get("KVMASK_VERIFY_TAG", "v2b")
    middle = ROWS // 2
    body = "Registry. Answer only with the mass.\n" + rows(middle, tag)
    body += "Sample %s-%03d: alloy-7, mass %s g\n" % (tag, middle, FACT)
    body += rows(ROWS - middle - 1, tag, offset=7, prefix="Later")
    question = "Question: what is the mass of Sample %s-%03d? Answer only with the number." % (tag, middle)
    tape = [item(1, body), item(2, question)]
    masked = {"upto_seq": 2, "view_generation": 1,
              "masked": [{"memory_id": "mem:%s:1" % tag, "start_seq": 1, "end_seq": 1}]}
    recalled = {"upto_seq": 2, "view_generation": 2, "masked": []}

    arms = [arm("full0", tape, None), arm("mask1", tape, masked)]
    arms += pressure(PRESSURE_ROUNDS)
    arms += [arm("mask2", tape, masked), arm("recall3", tape, recalled), arm("full5", tape, None)]

    by_label = {arm_result["label"]: arm_result for arm_result in arms}
    # Write-back is a property of the server's life, not of one arm: a row backed
    # up during an earlier run is still in host now, so the trace is read whole.
    whole = []
    if LOG.exists():
        with LOG.open(errors="replace") as stream:
            for line in stream:
                found = BUILD.search(line)
                if found:
                    whole.append({"node_id": int(found.group(1)),
                                  "key_len": int(found.group(2)),
                                  "backed_len": int(found.group(3))})
    to_host = [b for b in whole if b["backed_len"] < b["key_len"]]
    hits = [e for a in arms for e in a["mask_offload"]]
    checks = {
        "no_errors": all(a["seconds"] > 0 for a in arms),
        "full0_states_the_fact": by_label["full0"]["sees_fact"],
        "mask1_hides_the_fact": not by_label["mask1"]["sees_fact"],
        "masked_row_reached_host": bool(to_host),
        "masked_host_hit": bool(hits),
        "recall3_states_the_fact": by_label["recall3"]["sees_fact"],
        "full5_states_the_fact": by_label["full5"]["sees_fact"],
    }
    checks["write_back_side"] = checks["masked_row_reached_host"]
    checks["hit_side"] = checks["masked_host_hit"]
    verdict = all(checks[name] for name in
                  ("no_errors", "full0_states_the_fact", "mask1_hides_the_fact",
                   "masked_row_reached_host", "masked_host_hit",
                   "recall3_states_the_fact", "full5_states_the_fact"))
    report = {
        "verdict": "PASS" if verdict else "FAIL",
        "checks": checks,
        "masked_rows_to_host": to_host,
        "mask_offload_events": len(hits),
        "arms": [{k: v for k, v in a.items() if k not in ("backups", "mask_offload", "loads")} for a in arms],
        "backups_per_arm": {a["label"]: len(a["backups"]) for a in arms},
    }
    REPORT.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("verdict", "checks", "masked_rows_to_host",
                                             "mask_offload_events", "backups_per_arm")}, indent=1))
    print("· ".join("%s %ss%s" % (a["label"], a["seconds"], "" if not a["sees_fact"] else "·fact")
                    for a in arms))
    if not verdict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
