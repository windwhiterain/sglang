#!/usr/bin/env bash
# Serve MiniCPM5-2B (dense Llama, 4.8 GiB bf16) out of this tree.
#
# MODE=fast  the speed path: the configured attention backend, CUDA graphs on,
#            nothing of the memory view. Weights are fully resident.
# MODE=mask  the memory view: Triton eager, page size 1, gongga_memory armed.
#            KVMASK_OFFLOAD=1 adds the hierarchical (host) cache.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(dirname "$HERE")
MODEL=${MODEL:-/home/whting/kv-mask/models/MiniCPM5-2B}
VENV=${VENV:-/home/whting/kv-mask/.venv-sglang}
STATE=${STATE:-/home/whting/kv-mask/exp}
MODE=${MODE:-fast}
CTX=${CTX:-32768}
MEM_FRACTION=${MEM_FRACTION:-0.90}
MAX_RUNNING=${MAX_RUNNING:-1}
CHUNK=${CHUNK:-4096}
SERVED=${SERVED:-minicpm5-2b}

if [[ -z ${PORT:-} ]]; then
  PORT=$("$VENV/bin/python" -c \
    'import socket; s=socket.socket(); s.bind(("0.0.0.0",0)); print(s.getsockname()[1]); s.close()')
fi

EXTRA=()
# A served backend without a parser hands the model's own tool-call markup to the
# caller as output text. State both parsers for the model being served: this was
# the same hole the vLLM endpoint had.
if [[ -n ${TOOL_PARSER:-} ]]; then EXTRA+=(--tool-call-parser "$TOOL_PARSER"); fi
if [[ -n ${REASONING_PARSER:-} ]]; then EXTRA+=(--reasoning-parser "$REASONING_PARSER"); fi
# A template that only emits its thinking preamble when told to leaves the
# model with no place to think: unset is not the same as off.
if [[ -n ${TEMPLATE_KWARGS:-} ]]; then EXTRA+=(--default-chat-template-kwargs "$TEMPLATE_KWARGS"); fi
export KVMASK_STATS_FILE="$STATE/2b-$MODE-stats.jsonl"
: >"$KVMASK_STATS_FILE"
case "$MODE" in
  fast)
    EXTRA+=(--attention-backend "${ATTN_BACKEND:-flashinfer}")
    if [[ ${NO_GRAPH:-0} == 1 ]]; then EXTRA+=(--disable-cuda-graph); fi
    ;;
  mask)
    export KVMASK_MEMORY_RUNTIME=triton-eager
    export KVMASK_VIEW_DIR="$STATE/views2b"
    export KVMASK_UNMASKED_CONTEXT=${KVMASK_UNMASKED_CONTEXT:-$CTX}
    # The masked row stores more positions than it hands back: the tree core's
    # ledgers only agree while this states the masked figure there.
    export SGLANG_GONGGA_MASKED_LEDGER=1
    # SCHED_DEBUG=1 makes the scheduler state host_hit per request: it is the
    # only per-arm answer to "did this view come from host".
    if [[ ${SCHED_DEBUG:-0} == 1 ]]; then export KVMASK_SCHED_DEBUG=1; fi
    # OFFLOAD_DEBUG=1 traces the write-back path: cache_init states the policy,
    # evict_leaf and build_backup state whether a row left the device.
    if [[ ${OFFLOAD_DEBUG:-0} == 1 ]]; then export SGLANG_GONGGA_OFFLOAD_DEBUG=1; fi
    mkdir -p "$KVMASK_VIEW_DIR"
    EXTRA+=(--attention-backend triton --page-size 1 --disable-cuda-graph)
    if [[ -n ${MAX_TOTAL_TOKENS:-} ]]; then
      EXTRA+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
    fi
    if [[ ${KVMASK_OFFLOAD:-0} == 1 ]]; then
      EXTRA+=(--enable-hierarchical-cache
              --hicache-ratio "${HICACHE_RATIO:-1.0}"
              --hicache-write-policy write_back)
    fi
    ;;
  *) echo "MODE must be fast or mask, not $MODE" >&2; exit 2 ;;
esac

# Shadow the venv's sglang with this worktree; the venv keeps torch and the rest.
export CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:/home/whting/kv-mask/.compat/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/home/whting/kv-mask/.compat/cuda/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONPATH="$TREE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=${HF_HOME:-/home/whting/kv-mask/.cache/huggingface}
export SGLANG_CACHE_DIR=${SGLANG_CACHE_DIR:-/home/whting/kv-mask/.cache/sglang}
export SGLANG_JIT_CACHE_DIR=${SGLANG_JIT_CACHE_DIR:-/home/whting/kv-mask/.cache/sglang/jit}

# FOREGROUND=1 is the shape a supervisor wants: no nohup, no pid file, the
# process stays in this shell so systemd tracks the server itself.
if [[ ${FOREGROUND:-0} == 1 ]]; then
  exec env -u GONGGA_MODEL -u GONGGA_PROVIDER -u GONGGA_BASE_URL -u GONGGA_API_KEY \
    "$VENV/bin/python" -m sglang.launch_server \
    --model-path "$MODEL" --served-model-name "$SERVED" \
    --host 0.0.0.0 --port "$PORT" --api-key sk-fake \
    --context-length "$CTX" --mem-fraction-static "$MEM_FRACTION" \
    --max-running-requests "$MAX_RUNNING" --chunked-prefill-size "$CHUNK" \
    "${EXTRA[@]}" \
    >>"$STATE/2b-$MODE.log" 2>&1
fi
env -u GONGGA_MODEL -u GONGGA_PROVIDER -u GONGGA_BASE_URL -u GONGGA_API_KEY \
  nohup "$VENV/bin/python" -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name "$SERVED" \
  --host 0.0.0.0 --port "$PORT" --api-key sk-fake \
  --context-length "$CTX" \
  --mem-fraction-static "$MEM_FRACTION" \
  --max-running-requests "$MAX_RUNNING" \
  --chunked-prefill-size "$CHUNK" \
  "${EXTRA[@]}" \
  >"$STATE/2b-$MODE.log" 2>&1 &

PID=$!
echo "$PID" >"$STATE/2b-$MODE.pid"
echo "$PORT" >"$STATE/2b-$MODE.port"

for _ in $(seq 1 240); do
  # sglang answers 503 while the engine is still coming up: the status code is
  # the readiness signal, not curl's exit status.
  if [[ $(curl -sS -o /dev/null -w '%{http_code}' -m 2         "http://127.0.0.1:$PORT/health" 2>/dev/null) == 200 ]]; then
    echo "ready pid=$PID port=$PORT mode=$MODE tree=$TREE"
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "server died; tail of $STATE/2b-$MODE.log:" >&2
    tail -30 "$STATE/2b-$MODE.log" >&2
    exit 1
  fi
  sleep 1
done
echo "no /health after 240s; pid=$PID stays up, log $STATE/2b-$MODE.log" >&2
exit 1
