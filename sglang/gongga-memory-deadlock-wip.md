# Memory-mask decode deadlock — WIP root-cause (session benchmark/rig-fix)

## Signature (request kvmask-ba5e2d6f..., 2026-11-25 ~10:54 UTC)
Tape 57870, visible ~11268, view_generation 172, upto_seq 251. Chunked prefill
(2048) finished 10:54:05; decode produced ~13 tokens then FROZE. Scheduler
(sglang::scheduler) spins 100% CPU indefinitely. Second identical request
kvmask-c537656b... recv'd but NEVER admitted. Small requests still serve.

## Confirmed mechanism facts (read from fork, branch gongga/memory-view)
- `UnifiedRadixCache.load_back()` (unified_radix_cache.py ~1851) allocates device
  rows via `cache_controller.load()` (queues a CacheOperation in `load_queue`)
  and registers `ongoing_load_back[node_id]` (sparse/keep path APPENDS to a list).
- `cache_controller.start_loading()` (cache_controller.py ~1028) is the ONLY place
  that submits the H2D (`submit_host_to_device`) and appends the completion ack to
  `ack_load_queue`. It is called ONLY from `ready_to_load_host_cache()`
  (unified_radix_cache.py ~3800), which is called ONLY when get_new_batch_prefill
  builds a new prefill batch (scheduler.py ~4381).
- `loading_check()` (~3610) drains `ongoing_load_back` only when an ack's
  `finish_event.query()` is ready; polled every step via check_hicache_events <-
  _process_hicache_events <- get_next_batch_to_run.
- `is_fully_idle()` (scheduler.py ~5364) returns False while
  `len(tc.ongoing_load_back)!=0` or `len(tc.ongoing_write_through)!=0` (~5421).
- `on_idle()` stall path (~5281): when not fully idle it publishes load and does
  `time.sleep(0)` (no real sleep) -> permanent 100% busy-spin if a pending op
  never drains. LOAD_STALL_REFRESH_S=0.05 only bounds load publishes.

## Stats evidence (2b-mask-stats.jsonl tail, exact line order)
- 237706 load ba5e2d n=1577 ; 237707 mask_offload host_only=17651.
  1577+17651 = 19228 = host_hit: the sparse load-back put 1577 visible tokens on
  device, kept 17651 masked tokens host-only. This load WAS consumed by prefill.
- 237708..237717 mask_view mode=1 (extend) visible 8570->11265 (the chunked prefill).
- 237718..237720 mask_view mode=2 (decode) visible 11266->11268, then NOTHING.
- c537656b has NO load event and NO KDBG select -> never admitted.

## Ruled out
- Not CPU starvation (killing pytest orphans did not unwedge).
- Not a never-submitted load for c537656b (it was never admitted at all).
- The ba5e2d6f 1577-token load completed during prefill (forward used it), so the
  open question is why a pending op (load_back OR write_through) still pins
  is_fully_idle AFTER decode froze, and where ba5e2d6f/c537656b sit at that moment.

## Instrumentation ALREADY APPLIED (this session)
scheduler.py: added `_kv_stall_dump()` (once/sec, gated by KVMASK_SCHED_DEBUG) and
a call in on_idle's not-fully-idle branch. Prints KVSTALL {waiting, running,
chunked, result_queue, last_batch, ongoing_load_back, ongoing_write_through,
avail, evictable, load_queue, ack_load[(node_ids,ready)], ack_write[...]}.
py_compile passes. NOT yet committed; this is debug scaffolding to remove later.

## NEXT STEPS (native on peer after workspace move)
1. systemctl --user restart rig-2b.service ; wait ready (dial, not sleep).
2. Reproduce: drive ~58k tape, small visible window, forced evictions, TWO
   identical requests (2nd queued while 1st decodes), max_output ~4094. Probe
   shape in C:/resource/gongga/.worktrees/mask-2b/.dev/probe/mask_probe.py
   (remote://local). Endpoint 127.0.0.1:8313 /v1/responses, gongga_memory
   {upto_seq, view_generation, masked:[{memory_id,start_seq,end_seq}]}, items
   carry gongga_seq. KVMASK_UNMASKED_CONTEXT=20000, KVMASK_MEMORY_RUNTIME must be
   triton-eager (set by serve_2b.sh).
3. Read KVSTALL dump at freeze: which gate component is non-empty, where the two
   requests sit, whether ack finish_event is stuck False or queue never submitted.
4. Confirm exact deadlock, then structural fix (drain/complete the transfer, or
   idle gate must not pin on an uncompletable op, or abort with clear error).
   Keep mask semantics: masked KV host-offloaded, recalled KV restored at logical
   position. Remove _kv_stall_dump scaffolding before final commit.
5. Restart + verify reproduction completes decode, no spin. Commit fix on
   gongga/memory-view with clear message. Report root cause + sha + verification.

## Hard rules reminder
Kill only by pid from server.lock/home, never image name/broad sweep. No tests
without permission. Minimal changes; comments only invariant/contract. Do NOT
edit local C:/resource/gongga worktrees.

## REFINED FINDINGS (turn 2, native remote://whiting_main)
CONFIRMED structural asymmetry (the lead):
- write_backs ARE submitted every scheduler step: check_hicache_events ->
  flush_pending_backups (unified_radix_cache.py ~3759) -> start_writing (~3798).
- load_backs are submitted ONLY when get_new_batch_prefill builds a prefill batch:
  ready_to_load_host_cache (scheduler.py ~4381) -> start_loading. NOT in
  check_hicache_events. So a load registered in ongoing_load_back whose prefill
  batch never builds is never submitted -> ack never exists -> loading_check never
  drains it -> is_fully_idle False forever -> on_idle busy-spin (time.sleep(0)).

CONFIRMED c537656b non-admission mechanism:
- _get_new_batch_prefill_raw (scheduler.py ~4116) early-returns None when
  (running_batch.batch_is_full OR waiting_queue empty) AND chunked_req is None.
- batch_is_full set True when get_num_allocatable_reqs<=0; reset only when a
  request LEAVES running_batch (filter_batch shrinks bs) or batch empties. A
  frozen ba5e2d6f that never finishes/leaves keeps batch_is_full True forever ->
  c537656b never reaches the adder (no KDBG select) -> never admitted. Consistent
  with the log.

Instrumentation added this turn: schedule_policy.py KVLOAD (loaded vs promised,
sparse flag) after init_load_back, and KVORPHAN at the elif re-select return.
Both gated by KVMASK_SCHED_DEBUG. py_compile OK.

REPRODUCTION STATUS (synthetic probes did NOT wedge):
- verify_2b_offload.py / verify_big.py (4094 out) at ROWS=300 + 8 pressure rounds:
  produces a real masked host hit + sparse load-back. KVLOAD shows
  loaded==promised (e.g. 5439==5439 sparse=True), KVORPHAN=0, KVSTALL=0, verdict
  PASS. So the elif orphan path (loaded==0<promised) is RULED OUT as the trigger;
  sparse load-back commits fine in isolation.
- verify_conc.py (two concurrent mask2) at ROWS=300: both complete, no wedge.
- wedge_repro.py (58k tape, visible 11k, masked M1 + 6 pressure(330 rows) + two
  concurrent 4094): host_hit up to 75776, large sparse loads loaded==promised,
  KVORPHAN=0, KVSTALL=0, requests complete. No wedge.
- Pressure prompts must be <23318 input tokens (1500 rows rejected; 330 rows OK).
  Unmasked long requests (>23318) are rejected, so full0 arm fails at large ROWS.

RULED OUT: CPU starvation; elif orphan (KVORPHAN=0); write_through orphan
(start_writing runs every step); sparse load failure (loaded==promised always);
never-submitted load for c537656b (it never reached admission).

REMAINS: the exact trigger that stalls ba5e2d6f decode AND pins is_fully_idle in
the REAL bench (58k tape, visible 11268, view_generation 172, scattered single-seq
masks across 251 seqs, two identical requests). Synthetic probes do not reproduce
the bench's cache/concurrency state. The decisive observation is the KVSTALL dump
at a real wedge: which of {ongoing_load_back, ongoing_write_through, result_queue,
waiting/running placement, ack finish_event ready} is stuck. The instrumented
service is live on 8313; a real bench run against it will print KVSTALL once/sec.

NEXT: obtain a real-bench wedge (parent holds bench runs) against the instrumented
service, read KVSTALL to pin the exact idle component, THEN apply the structural
fix (submit/drain pending load_backs symmetric with write_backs, or idle gate must
not pin on an uncompletable op, or abort with clear error), preserve mask semantics,
remove KVSTALL/KVLOAD/KVORPHAN scaffolding, restart+verify, commit gongga/memory-view.

## TURN 3: retraction is the trigger area
bench_shape.py (251 seqs, scattered single-seq masks matching the harness admission
pattern, visible ~11k, M1 + 8 pressure + two concurrent 4094): R2/R3 got HTTP 503
"Retracted under decode memory pressure without a KV backup. Retry later." So the
scattered-mask shape DOES drive decode retraction. But these aborted cleanly
(KVSTALL=0, scheduler CPU 5.5%, no spin) because release_req returned False (backup
failed, host pool full from M1+pressure backups).

The bench wedge differs: its retraction backup SUCCEEDS -> request re-queues ->
re-admits via sparse load-back -> orphan -> spin. To reproduce, host pool must have
space for the backup (fewer pressure rounds).

KEY: server_args disaggregation_mode=null, BUT release_req (schedule_batch.py 2362)
comments "The config bag reflects role flips; server_args keeps the launch role."
get_disagg().disaggregation_mode is flipped to DECODE at runtime by the gongga mask
runtime to enable backup_kv_cache / offload. So retraction resume goes through the
disagg-decode path: decode_hicache_mixin.py init_load_back@244 +
ready_to_load_host_cache@318; is_fully_idle also pins on
disagg_decode_prealloc_queue.retracted_queue (scheduler.py 5423/5435).
restore_kv_cache (unified_radix_cache.py) has NO callers -- dead code; resume is via
init_load_back (async, registers ongoing_load_back).

Root-cause direction (strong, not yet dump-confirmed): a retracted sparse request's
resume load_back registers ongoing_load_back, but its submission/drain is tied to a
batch/prefill path that never runs while batch_is_full stays stuck (frozen request
never leaves running_batch), so is_fully_idle stays False and on_idle busy-spins.

## TURN 4-5: DEFINITIVE idle-spin finding + comprehensive dump
The post-probe 101% CPU spin is NORMAL, not a pin: the comprehensive dump shows
fully_idle=TRUE, disagg_mode=NULL, every term empty, yet CPU 101%. Cause:
sleep_on_idle=false -> idle_sleeper=None -> maybe_sleep_on_idle() no-op -> the idle
loop spins by design. Small requests serve fine in this state. So the idle spin is
NOT the bug; the bug is a request stuck holding its slot (ba5e2d6f frozen decode).

Comprehensive _kv_stall_dump now covers EVERY is_fully_idle term: fully_idle result,
disagg_mode, dllm_staging, pp_drained, grammar_q, prealloc_q.queue, retracted_q,
transfer_q, deferred_rel, ongoing_offload, hisparse_staging, ongoing_load_back,
ongoing_write_through, ongoing_prefetch, ongoing_backup, load_queue, ack_load.
Fires every get_next_batch_to_run (1/sec). Ready to capture the real pin.

Code-confirmed drain asymmetries (candidate fixes):
- load_back: start_loading only on prefill-batch build (ready_to_load_host_cache),
  NOT in check_hicache_events. FIX APPLIED (uncommitted): flush_pending_loads in
  check_hicache_events submits orphan loads every step, symmetric with
  flush_pending_backups. Safe: normal loads are queued+submitted within one
  get_new_batch_prefill pass (after check_hicache_events), so only orphans are flushed.
- decode offload: DecodeKVCacheOffloadManager.check_offload_progress (drains
  ongoing_offload) is called ONLY via drain_before_retraction (scheduler 4511), not
  per step. ongoing_offload pins is_fully_idle in DECODE mode (5454). But this service
  is NULL mode -> decode_offload_manager=None -> ongoing_offload null. The DECODE-mode
  flip is PD role_switch (role_switch.py), not triggered by my probes.

VERIFICATION with flush_pending_loads fix:
- verify_big (sparse load-back + recall): VERDICT PASS, all mask semantics checks
  (mask1 hides fact, masked_host_hit, recall3 states fact). Mask semantics preserved.
- verify_conc ROWS=600 (concurrent sparse load-backs): mask2a/mask2b complete, recall
  fact. No wedge.
- bench_shape R2+R3 retry (visible 11680, under 20000 cap): completes ok. No orphan
  load_back ever appears in the dump (ongoing_load_back always empty).

REPRODUCTION BLOCKER: synthetic probes never create the stuck request. Requests
either complete (host_hit=0 full path, or sparse commits fine) or 503-abort
(retraction backup fails: needs ~58k host slots for the full sparse row, host full).
The real bench wedge needs retraction backup SUCCESS -> resume -> stuck. Could not
synthesize the host accounting. would_refuse cap: visible+output must be <20000
(KVMASK_UNMASKED_CONTEXT); bench 11268+4094=15362 OK.

ASK: parent run the WEDGING bench (home-50245 retry variant) against the instrumented
service on 8313. The comprehensive dump will print the exact non-empty pin term
(whatever mode). Then fix precisely, verify, remove scaffolding, commit.

## 2026-11-28 — what the wedge actually is (measured, with gate labels)

`schedule_policy.py` now labels every `return AddReqResult.NO_TOKEN` with
`KDBG ntgate <def>:<n>`. At the wedge the only label printed is
`_select_prefill_admission_inner:8` — the `_check_prefill_budget` verdict — and the numbers
are:

    select  total=4193 -> NO_TOKEN
    nofit   remaining_total=68  available=49  full_evictable=19

So the pool is completely held and **68 tokens can be freed**, while the request needs 4193.
It is NOT an oversized answer reservation: with max_new cut to 0 the request still needs
~99 tokens, so no trim can admit it. Two guards written for the reservation theory
(`6f38c9b`, `892755f`) therefore never fire, and `KDBG init_req room` never fires either --
by the time a request arrives the pool is already full.

What holds the pool: a masked requests own prefix is request-private and protected

## 2026-11-28 — what the wedge actually is (measured, with gate labels)

`schedule_policy.py` now labels every `return AddReqResult.NO_TOKEN` with
`KDBG ntgate <def>:<n>`. At the wedge the only label printed is
`_select_prefill_admission_inner:8` — the `_check_prefill_budget` verdict — and the numbers:

```
select  total=4193 -> NO_TOKEN
nofit   remaining_total=68  available=49  full_evictable=19
```

The pool is completely held and **68 tokens can be freed**, while the request needs 4193.
It is NOT an oversized answer reservation: with `max_new` cut to 0 the request still needs
~99 tokens, so no trim can admit it. The two guards written for the reservation theory
(`6f38c9b`, `892755f`) never fire, and `KDBG init_req room` never fires either — by the time
a request arrives the pool is already full.

What holds it: a masked request's own prefix is request-private and protected
(`req.gongga_sparse_prefix`, `kv.memory_sparse_protected_end`), so with two requests in
flight at ~10–11k visible each the 23323-token pool is exhausted and `evictable` reports
almost nothing.

So the wedge is: **the pool cannot be freed, and the scheduler retries the refusal every
step instead of reporting it.** The fix is a decision, not arithmetic:

- when nothing is running, nothing is chunked and nothing was admitted, the refusal is
  permanent → answer it with an error (the `set_finish_with_abort` / abort-output path)
  instead of spinning; or
- make a non-running request's protected masked rows releasable.

`SGLANG_REQ_WAITING_TIMEOUT=600` is the only thing that breaks the spin today.

## 2026-11-28 — TTFT 20–30 s: a sparse row is never inserted (unfixed)

Measured in `bench-ctn/home-16492` (diff mode, tape reached 47 030):

```
ttft_ms = 22100      tps = 51.9
input=35840 cached=35788   (27 re-prefilled)
input=41249 cached=35754   <- a view change drops the match back here
input=44109 cached=35754   (8355 re-prefilled)
input=47030 cached=35754   (11276 re-prefilled)
```

`cached` freezes at 35 754 after the view change at input 41 249 and never advances
again, so every later request re-prefills everything past it — 8–11k tokens, which is
where the 20–30 s goes.

Cause, high confidence: a masked (sparse) request sets `skip_radix_cache_insert = True`
(`gongga_prefill.mark_sparse_row`, and the sparse branch of `_load_back_transfers`), so
nothing past the divergence point is ever inserted into the radix tree. Once a view
change invalidates the cached prefix, the tree can never catch up.

Next: let a sparse row be inserted with its holes. The per-position `(token, mask)` key
already separates views; what has to be decided is what a hole position publishes, since
`sparse_prefix` puts slot 0 (the allocator's reserved dummy) there.
