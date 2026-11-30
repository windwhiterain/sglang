# The rig's deployment

The code is in this repository (`gongga/serve_2b.sh`, `gongga/bench_2b.py`,
`gongga/verify_2b*.py`). These files are what starts it on `whiting_main`, copied out of
`~/.config/systemd/user` so a second machine can be stood up from the tree alone.

## Install

```bash
cp rig.service rig-2b.service ~/.config/systemd/user/
mkdir -p ~/.config/systemd/user/rig-2b.service.d
cp rig-2b.service.d/*.conf ~/.config/systemd/user/rig-2b.service.d/
systemctl --user daemon-reload
systemctl --user enable --now rig.service rig-2b.service   # 8310 is rigd, 8313 the model
```

`rigd` (`rig.service`, port 8310) is the single door the harness speaks to: it holds one
8 GB card, swaps the model only when idle, and forwards `/v1/*` to the backend on 8313.
The harness roster names `http://<rig>:8310/v1` — never 8313, or a swap and a request
would race.

## What the service states, and why

| variable | value | why |
|---|---|---|
| `MODE` | `mask` | the memory view: Triton eager, page size 1, `gongga_memory` armed |
| `KVMASK_OFFLOAD` | `1` | masked KV goes to host; the device keeps the visible window |
| `KVMASK_UNMASKED_CONTEXT` | `20000` | the visible input+output ceiling this rig enforces; a request over it is refused, and the harness answers by masking |
| `CTX` | `131072` | the model's own `max_position_embeddings`; the tape may reach it |
| `CHUNK` | `2048` | chunked prefill; the pool is 23 323 tokens, so a chunk must fit beside the visible window |
| `MAX_RUNNING` | `2` | two concurrent sessions, which is what the shared tree is measured under |
| `MEM_FRACTION` | `0.78` | of 8 GB; the rest is weights (4.8 GB bf16) and CUDA context |
| `TOOL_PARSER` / `REASONING_PARSER` | `minicpm5` / `deepseek-r1` | without both, the model's tool markup reaches the caller as text |
| `TEMPLATE_KWARGS` | `{"enable_thinking": true}` | a thinking model with no place to think writes its reasoning into the answer |

The four drop-ins add: an admission waiting timeout (a request the pool can never hold
fails instead of spinning), a prompt dump, an admission trace file, and the bench knobs
(`CTX`, `CHUNK=2048`, `HICACHE_RATIO=4`, `SCHED_DEBUG`, `OFFLOAD_DEBUG`).

## What is deliberately not here

- **weights** — `/home/whting/kv-mask/models/MiniCPM5-2B`, not distributable from here;
- **the venv** — `.venv-sglang` (sglang 0.5.23's dependencies plus torch), and `.compat/cuda`
  for the driver/toolkit mismatch this card has;
- **`exp/rigd.py`** — the swap daemon, which lives beside the venv rather than in the tree;
- **the roster entry** — `rig-lan/minicpm5-2b` is a provider row with `api =
  "openai-responses-memory-mask"`, `base_url = http://<rig>:8310/v1`, `unmasked_context =
  20000`, `context = 131072`; keys never go in a repository;
- **the baseline commit** — `sglang-gongga`'s `master` is a locally committed snapshot of
  the installed sglang 0.5.23 tree (`gongga-base` on the fork), which is what every patch
  in this branch is a diff against.
