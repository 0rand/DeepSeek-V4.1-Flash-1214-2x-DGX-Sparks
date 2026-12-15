# Full metrics suite and Prometheus upgrade plan

Status: candidate built and live-qualified on the owned fork (`main-0rand`, `zig/patches-upstream/0075`–`0079`).
Image `tensorfold-dsv41:dsv41-mul1-tp2-5f8d35027422` (`sha256:e3a4b977...`) is running with the preserved
baseline image `tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303` (`sha256:5f997fdb...`) retained for rollback; memory
floors and `scripts/local.sh` are unchanged. Live passes: API smoke, vision encode+telemetry, KV limits/pool, auth
401/200, canonical scrape parsing, Prometheus rules, decode/multi/prefill/needle benchmarks, sequential baseline
parity. Live blockers (receipts in `~/.local/state/dsv41-tensorfold/qualification-20261215-candidate/`): sessions/
spill disabled in the existing 4-slot recipe (no `TF_DSV41_SESSION_SLOTS=1`), so spill/KV resume/idle gates fail
honestly; concurrent token outputs vary run-to-run on both candidate and baseline (pre-existing); head `/metrics`
shares unauthenticated `0.0.0.0:8100` while `API_KEY=0`; optional allocation/admission failure counters lack native
producers. See [`tools/PORT-VALIDATION.md`](tools/PORT-VALIDATION.md) for the remaining gates and rollback, and
[`REPORT.md`](REPORT.md) for the full implementation/rollout log. The pair has been restarted with
`TF_DSV41_SESSION_SLOTS=1` and `TF_DSV41_SESSION_RAM_MIB=25`; both ranks report `sessions`/`spill` active and
`/sessions` is mounted on NVMe. The restarted pair recovered 31 spill files per rank and resumed 392,096 prompt
tokens from NVMe (`spill_loaded_bytes_total=751,104,000`), confirming the SSD spill/restore path (see `REPORT.md`
section 14).

## 1. Recommendation and baseline

Keep TensorFold pinned at `83b5b7f186570f74066f31454b43f499d54a8628` (installed native release 1.4.2), keep the current 74 optimization/vision patches, and add a focused telemetry patch series. Do not mix this work with a model upgrade, scheduler-policy change, precision change, memory-floor adjustment or transport optimization.

Target: DragonCave rank 0 + DragonForce rank 1, TP=2, GB10, Mia 1214 EXL3 mul1, four slots, context 1048576, logical KV pool 2097152 tokens, replicated `KV_SPLIT=0`, session disk budget 64 GiB, and the existing vision/video sidecar.

Baseline constraints verified during planning:

- The image builds only `zig/patches-upstream/*.patch`; the older `zig/patches` cache/spill patches are not active.
- 1.4.2 already defines failure/refusal/wait reasons, restore fallbacks, prompt-size histograms, tool-envelope counters and cache-reuse reasons. Reuse those names and producers.
- DeepSeek advertises session-backed prompt-cache capability, but its session store still does not populate the generic live cache/pool/spill census.
- Normal no-trace serving preserves `LaneHost.load`. The optional token recorder still drops it. Patch 0074 installs vision directly and does not use the former native-vision wrapper.
- `TF_DSV41_PREFILL_PIECES` is not enabled in the inspected configuration. Ordinary work accounting can operate; round-planner work remains a separate qualification case.
- Port 18950 is a length-prefixed binary vision RPC socket, not an HTTP endpoint. Do not send Prometheus HTTP to it or multiplex HTTP into that protocol.
- `API_KEY` defaults to 0 in this recipe. Remote telemetry exposure needs an explicit access-control design, not an automatic `--metrics-open` addition.
- The current `prepared_state()` does not fingerprint the bind-mounted vision Python assets. Image identity alone will not identify a changed sidecar implementation.
- Live API probes were connection-refused during planning. Installed CLI options were inspected, but no new live scrape or performance result is claimed. A healthy, reproducible baseline is a qualification prerequisite.

The earlier EngineMetrics porting report describes the 1.2.5 deployment. Its old vision-wrapper diagnosis must not be copied wholesale into this 1.4.2 plan.

## 2. Definition of the full suite

The deliverable covers engine serving, scheduler work, logical KV capacity, rank-local resources, RAM/NVMe sessions, speculation, latency, vision/video, and the consumers needed to use them. Existing metrics retain their meaning. New names in this document are the implemented contract in the candidate fork; live-model claims still require the qualification runbook.

All native/sidecar families use the existing `tensorfold:` namespace. Counters use `_total`, durations use `_seconds`, memory uses `_bytes`, and ratios are in `[0,1]`. Standard Prometheus/node/GPU exporters retain their own namespaces.

| Group | Reuse from 1.4.2 | Add or connect | Producer and scope |
| --- | --- | --- | --- |
| Request lifecycle | `requests_running`, `requests_waiting`, `requests_started_total`, `request_refusals_total{reason}`, `request_failures_total{reason}`, disconnects and admission families | `requests_finished_total{outcome="stop|length|cancelled|error"}`; cancellation breakdown by bounded phase/source; finish exactly once | Server admission and engine terminal transitions; logical request counts on rank 0 only |
| Scheduler work | `scheduler_tokens_total{mode="prefill_compute|prefill_cache|decode"}`, `prefill_busy_seconds_total`, waiting reasons, requeues, background yields | Complete DeepSeek publication; correct work/time accounting under the round planner; stream-state counts and actual fill progress | LaneHost and DeepSeek scheduler; logical work on rank 0 only |
| Prefill batching | Existing fill totals and `filling_prompt_tokens_left` when supplied | `prefill_batches_total`, `prefill_pieces_total`, `prefill_rows_total`; decode-step token/verify-row distributions if measured at the shared-forward boundary | Count a shared forward once, a logical prompt piece once, and unpadded computed rows explicitly; never once per layer/rank |
| Logical KV pressure | `kv_capacity_mode`, `lanes_free`, `kv_pool_capacity_tokens`, `kv_pool_available_tokens`, `kv_pool_reclaimable_tokens`, `kv_pool_promised_tokens`, optional run availability | Connect actual DeepSeek paged-pool census without changing allocation/admission ownership | Rank 0 publishes TP-group logical capacity once; physical pages/bytes are separate per-rank diagnostics |
| Retained RAM sessions | Session-backed cached-token counters and cache-reason counters | `session_ram_entries`, `session_bounded_bytes`, `session_kv_bytes`, `session_resumes_total{tier="ram|nvme"}`, eviction counts | Family session store; entry count, bounded snapshots and entry-only KV pages remain distinct |
| NVMe/spill | Existing internal Store/Disk bookkeeping and `restore_fallbacks_total` | Budget/charged/file bytes, live entries, writes/reads/restored tokens, active/pending work, classified failures, restore/write histograms, filesystem free space and recovery results | Each rank's session tier; no inference from generic `memory.cache` |
| Latency | E2E, TTFT, prefill, decode, TPOT and prompt-size histograms; conditional queue histogram | True server-observed token-availability ITL; optional separate stream-chunk interval/backpressure timing | Server generation/output path; explicit observation intervals, fixed buckets |
| Speculation | Drafted/accepted token totals, decode rounds and draft-source metadata | Source-specific proposed/verified/accepted counts; bounded per-position verified/accepted counters; depth and tokens-per-round distributions | Actual draft/verification commit boundaries; distinguish DSpark and copy drafts |
| Memory and startup | Rank-local device-held/peak, process RSS, `/v1/memory`, draft-KV and pool-sizing metadata | Actual admission floor/headroom, allocation/admission failures, startup phase durations, per-rank resource identity | CPU-side resource/admission bookkeeping; no scrape-time CUDA query or synchronization |
| TP/Engram/graphs | Existing transport, phase, Engram and graph bookkeeping where available | Rank-local TP wait/error counts and coarse durations; Engram read bytes/waits/hits; graph capture/replay/eager/floor events | Existing operation boundaries, not poll loops or per-kernel event tracing |
| Vision/video | Current sidecar and native bridge | Encoder/video requests, in-flight work, images/frames/rows, preparation/RPC/encode durations, bounded rejection/error classes, allocated memory | Separate native bridge versus Python encoder ownership; no double counting |
| Tool/compute activity | `kept_tool_calls_unoffered_total`, `kept_tool_calls_malformed_total`, existing receipts/phase data | Bounded external-tool emission outcomes and built-in compute/runner execution outcomes where enabled | Do not equate emitted external calls with executed built-in calls or runner cells |
| Host/hardware | Existing process/resource values | Standard host RAM/disk/CPU/network collector; validated NVIDIA collector if GB10 supplies reliable values | Independent host/hardware collector, not an invented model-throughput estimate |

A literal copy of another engine's metric names is not the objective. Native-inapplicable scheduler fairness or hardware MFU is explicitly unsupported unless there is a real producer and defined semantics. Do not manufacture GPU utilization from tokens/s or held bytes.

### Lifecycle invariants

- HTTP status counters, model outcomes, refusals and engine failures are different views. HTTP 200 is not proof of a successful generation.
- Every accepted engine request reaches exactly one terminal outcome. Within an engine generation, accepted requests reconcile with queued, running and terminal requests; pre-queue HTTP refusals are separate.
- Cancellation during queue, prefill, restore or decode is counted at the actual terminal transition, not every cancellation signal.
- Request totals cover committed reasoning and answer tokens consistently with API usage. Transport retries and internal tool/runner work are not silently mixed into client-request totals.
- A single producer owns each counter. Serializer and scrape code never increment model-work counters.

## 3. Endpoint contract and scrape topology

Keep the current main endpoints and add two small, metrics-only HTTP listeners. The ports below are proposed defaults; verify that they are free before implementation/rollout.

| Endpoint | Status | Contents and restrictions |
| --- | --- | --- |
| Head `:8100/metrics` | Existing, extend | Serving/request counters, logical scheduler/KV data, and rank-0 physical resources |
| Head `:8100/v1/metrics` | Existing alias | Same representation and authorization policy as `/metrics`; not a second production scrape target |
| Head `:8100/v1/load` | Existing, extend | Atomic JSON diagnostic view of the same ledger, including supported session/pool groups and feature/freshness metadata |
| Head `:8100/v1/memory` | Existing, extend | Memory budgets, scopes, physical/rank-local allocation and current sizing/hold diagnostics |
| Worker `:8101/metrics` | New | Rank-1 physical resources, local session/disk state and TP counters; no duplicate cluster request/token totals |
| Vision `:18951/metrics` | New | A separate HTTP listener in the sidecar process; does not acquire its encode lock or execute inference |
| Vision `127.0.0.1:18950` | Unchanged | Binary encoder/video RPC only; not a Prometheus target |

The new listeners default to loopback. A remote Prometheus server requires explicit management-interface binding plus authentication and network ACLs. The encoder RPC stays on loopback. Keep Prometheus/Grafana off the memory-constrained inference pair unless their memory cost is separately qualified.

```mermaid
flowchart LR
    A[Rank 0 engine-owned counters] --> B[Published snapshots]
    B --> C[Head API metrics and JSON diagnostics]
    D[Rank 1 follower-owned counters] --> E[Worker metrics-only HTTP]
    F[Vision/video counters] --> G[Sidecar metrics-only HTTP]
    C --> P[Prometheus collector]
    E --> P
    G --> P
    C --> T[EngineMetrics TUI]
    P --> H[Dashboards and alerts]
```

### Wire behavior

- Continue Prometheus text exposition `text/plain; version=0.0.4`. Do not add a competing exporter proxy, OpenTelemetry bridge or redundant metric namespace for this upgrade.
- Escape labels correctly, preserve finite values, emit cumulative histogram buckets and a `+Inf` bucket equal to count, and keep HELP/TYPE metadata correct.
- `/metrics` remains useful during loading, parking, draining and stalls: retain process/lifecycle counters and expose state, but omit engine gauges that cannot honestly be sampled. A dead worker is `up=0`, not a fabricated healthy zero snapshot.
- Export a bounded `telemetry_feature_info{feature,state}` diagnostic family with `state="active|disabled|unsupported"`, plus producer snapshot timestamps and separate last-work-progress time. Freshness checks distinguish idle, active and nonpreemptible backend phases: an unchanged idle counter is not stale, and an unavailable producer is not replaced with zero measurements.
- HTTP scrape handlers read bounded published snapshots. No CUDA synchronization, filesystem traversal, TP collective, remote-rank RPC, model generation or media decoding is permitted in a scrape path.
- Keep existing debug peak-reset operations out of scrape URLs. Scraping is read-only.
- Additive JSON fields come from the same producer snapshots as their Prometheus counterparts. Preserve current schema/field meanings; do not reconstruct the retired health object through duplicate code paths.

### Security and counting scopes

- Reuse the head API's existing key policy where enabled. Do not silently enable API authentication and break clients as a side effect of telemetry work.
- With the current `API_KEY=0` profile, remote exposure is blocked until a management-only ACL or route-aware authenticated ingress is in place. Do not add `--metrics-open` on the existing all-interface API as the default solution.
- New worker/vision listeners accept only their read-only diagnostic routes, cap concurrent connections/body/header sizes, and use a metrics-only token file for non-loopback access. Never reuse the TP rank secret or bake credentials into an image.
- Use an existing TLS-capable management ingress when bearer credentials traverse an untrusted network. Do not invent a separate native TLS stack or expose an inference-capable API key through an unauthenticated scrape configuration.
- Scrape the head API once, the worker once and vision once. Configure static `cluster`, `node` and component target labels. Avoid an additional duplicate head-resource scrape.
- Add explicit rank identity to rank-local resource/session/transport families. Logical request/work/KV-capacity families remain head-owned and are not emitted again by the worker.
- Do not sum logical pool capacity across TP ranks. This is wrong for both replicated KV and many split-KV quantities. Physical bytes and physical I/O may be summed only when explicitly rank-local and non-overlapping.
- Labels are bounded enums, static topology, finite pool names and positions bounded by the engine's supported draft depth. Never label by request/chat IDs, prompt hashes, arbitrary tool names, URLs, paths, raw error messages or secrets.

## 4. Porting the cache and spill implementation

Reuse the prior `deepseek-v41-zig-pr65` producer/publication design, not its obsolete field accesses or whole old patch files:

1. Read mutable family pool/session state on its owning engine/tier thread.
2. Maintain cheap counters where state changes. Publish a value snapshot under the current host/ledger synchronization contract.
3. Serialize the snapshot outside the producer critical section.
4. Use the existing `load_ledger.Producer` capacity/pool/work contracts wherever their semantics already match.

Do not call an admission-owning hook merely to obtain observability. In particular, changing who owns a paged pool's reservations is not a telemetry fix. Connect an observational census without changing how requests are admitted or KV is allocated.

### Proposed retained-session and spill contracts

| Family | Type | Definition |
| --- | --- | --- |
| `session_ram_entries` | Gauge | RAM-resident retained session entries, excluding disk-only entries |
| `session_bounded_bytes` | Gauge | Bounded retained snapshot storage; not KV pool pages |
| `session_kv_bytes` | Gauge | Entry-only KV page bytes on this rank |
| `session_resumes_total{tier}` | Counter | Successful logical resumes from RAM or NVMe |
| `spill_budget_bytes` | Gauge | Configured session-tier budget |
| `spill_charged_bytes` | Gauge | Budget-accounted bytes (`Disk.used`/charges), not necessarily physical file sizes |
| `spill_stored_bytes`, `spill_entries` | Gauges | Physical live-file bytes and live disk records |
| `spill_written_total`, `spill_written_bytes_total` | Counters | Successfully committed physical writes and written bytes |
| `spill_loaded_total`, `spill_loaded_tokens_total` | Counters | Successful logical disk restores and logically restored prompt tokens, once per restore, not once per delta/base file |
| `spill_loaded_bytes_total` | Counter | Actual disk-read I/O bytes; distinct from successful logical restored tokens |
| `spill_restores_active`, `spill_writes_pending` | Gauges | Current restore and queued-write activity |
| `spill_restore_seconds`, `spill_write_seconds` | Histograms | Actual operation durations, with outcome handling documented before implementation |
| `spill_write_failed_total`, `spill_crc_failed_total`, `spill_load_failed_total`, `spill_load_unfit_total` | Counters | The specific failure/fit decision, not a relabelled aggregate bad-file count |
| `spill_disk_free_bytes` | Gauge | Cached filesystem free-space measurement for this tier |
| `spill_recovery_total{outcome}` | Counter | Bounded recovery outcomes after restart, such as recovered, rejected and invalid |

The pre-existing restored-token and percentile accounting has to be ported or reintroduced at current success/failure sites. A cumulative `restore_ns` value cannot produce p50/p95. Prefer a fixed-bucket histogram rather than fixed percentile gauges.

Capacity waits are not failed reads. Count attempts, logical operations and wait episodes distinctly; do not increment an error on every polling iteration. `Disk.stats.bad` must not stand in for every write, CRC, read, fit or restore failure.

Maintain entry/file census incrementally. Sample filesystem free space on tier maintenance at a bounded cadence; never on the decode hot path or each HTTP scrape. Publish its timestamp so stale data is visible.

## 5. Scheduler, latency and speculation details

### Work and progress

- Preserve the existing `scheduler_tokens_total` mode meanings. Count computed prompt tokens separately from restored cache tokens.
- Ordinary prompt execution and `TF_DSV41_PREFILL_PIECES=1` must both publish the same logical work contract. The current round-planner null-work path needs explicit accounting, not an unconditional removal of its guard.
- Shared-forward busy time is counted once per shared call, not once per request in the batch.
- Expose stream counts for admitted, prefill, decode and paused states from real lifecycle data. Queue count remains separate.
- Publish actual prefill total/remaining/processed work and a workset revision in JSON diagnostics. Reuse the existing fill fields and `fill_unknown` behavior where possible.
- Derive ETA only for a defined, stable workset with a measured positive rate. Changing concurrent work or unsupported progress is unknown, not an invented ETA.
- Define batches, logical pieces, unpadded computed rows and physical verify rows before adding distributions. Do not infer these from completed prompt totals.

### Latency

- Keep current E2E/TTFT/prefill/decode/TPOT histograms and enable the existing queue-phase histogram for full-suite qualification through recipe forwarding of `TENSORFOLD_PHASE_METRICS`.
- Add `inter_token_latency_seconds` for server-observed committed-token availability. Exclude first-token wait. Tokens arriving together in one speculative callback have zero internal availability gaps; never distribute the round duration evenly to manufacture a smooth ITL.
- A separate `stream_chunk_interval_seconds` or measured write-backpressure family describes output batching, not the same token-level interval or client-observed network latency.
- Accumulate fixed-size latency state locally and merge at appropriate boundaries; do not allocate or take a global metrics lock for each token.
- Correct the existing `request_decode_seconds` HELP description: seconds/tokens is not tokens/second.

### Speculation

- Preserve existing compatibility totals. Add source-specific proposed/verified/accepted counts only where the actual source is known.
- Per-position counters use the configured supported depth as a finite bound. Do not silently truncate positions or assign copy drafts to DSpark.
- Separate proposals generated, proposals actually verified and proposals accepted. Cancellation/unused draft work must not inflate acceptance.
- Compute dashboard acceptance and tokens/round from the correct matched counters. Do not sum native and compatibility aliases.

## 6. Per-rank, transport and vision instrumentation

### Follower/rank resources

The current `tf-dsv41 follow` interface has no metrics listener. Add a minimal, bounded HTTP exporter to that process; do not launch another model or depend on rank 0 polling it.

Reuse common resource/session serializers and snapshot types. The follower's own execution thread publishes its allocation, session I/O and transport state. A scrape does not issue a TP command or wait for the other rank.

Expose static `rank_info`, device-held/peak, session physical resources, actual memory-floor/headroom values, and bounded TP wait/error counters. Record coarse waits at existing operation boundaries, not in every polling iteration or with CUDA events on every kernel. Where existing Engram/graph phase counters already measure the desired event, publish those rather than duplicate instrumentation.

### Vision/video

Add a separate HTTP metrics listener on proposed port 18951 to `tools/vision/vision_encoder.py`. Keep port 18950's framing and RPC payloads unchanged.

- Proposed families: `vision_encoder_requests_total{outcome}`, `vision_requests_active`, `vision_images_total`, `video_frames_total`, `vision_rows_total`, `vision_encode_seconds`, `video_decode_seconds`, and allocated-memory gauges.
- Native bridge families separately measure preparation/RPC time and bridge failures. Engine request count and encoder invocation count are not the same workload.
- Error/rejection classes are fixed enums: limits, bad media, decode failure, timeout and internal failure. Never label by source URL or input dimensions.
- Metrics HTTP uses a short telemetry-state lock, never the existing `_lock` that serializes encoding/model unload. It performs no encode, load, unload or `torch.cuda.synchronize()`.
- Reuse existing timing boundaries where available. Do not add extra GPU synchronization just to improve metric precision.
- Include vision Python asset digests in deployment identity. Bind-mounted code changes must not masquerade as an unchanged image/configuration.

## 7. Implementation phases and ownership

These phases are all part of the full-suite proposal. A phase boundary is not permission to call a partial exporter the complete suite.

| Phase | Owning surfaces | Deliverable | Exit gate |
| --- | --- | --- | --- |
| 0. Establish baseline | Recipe/runtime qualification | Healthy matched pair, exact configuration/image/vision digests, raw baseline scrapes and generation receipts | Baseline requests succeed; existing boot/NoSlot/fail-fast defects are recorded and resolved separately, not hidden by telemetry |
| 1. Integrate current contracts | Upstream `serve_engine`, LaneHost/load ledger and server serializers; recipe env forwarding | Recorder forwarding, feature/freshness metadata, current failure/wait/cache-reason consumption, queue phases | Trace off/on and whole/piece prompt fixtures preserve telemetry and terminal accounting |
| 2. Port pool/session/spill snapshots | DeepSeek session adapter, `sessions/store`, `sessions/pool`, `sessions/disk`, canonical load/status serialization | Logical pool census plus accurate per-rank RAM/NVMe metrics | Cold/RAM/NVMe/eviction/recovery/corruption/cancellation invariants pass |
| 3. Complete work and request timing | Scheduler/round planner, generation and output paths | Work/progress/batching, terminal outcomes, ITL/chunk timing and speculative source/position metrics | Concurrent and speculative paths conserve counts and preserve tokens |
| 4. Add follower and vision telemetry | Follower entry/TP/resource hooks; sidecar/native bridge | Independent rank-1 and sidecar HTTP endpoints; rank/transport/vision suite | Worker or encoder failure does not block the head scrape; no RPC protocol change |
| 5. Extend consumers | EngineMetrics, qualification helpers, Prometheus configuration/rules | Label-aware panels, percentile/rate rules, scoped scrape jobs, alerts and current-contract test readers | Every supported group is exercised and shown; missing/stale/disabled are distinct from measured zero |
| 6. Qualify and promote | Candidate image/recipe release | Exactness, fault, performance, memory/security and rollback receipts | All required gates pass; explicit coordinated rollout decision |

Land native changes as focused patches using the next free numbers after `0074`, with separate reviewable units for hook forwarding, pool/session census, spill accounting, work/outcomes/latency, and rank/vision exporters. Keep the upstream revision fixed for the telemetry qualification so regressions are attributable.

Only `zig/patches-upstream` participates in this image. Do not revive the entire legacy patch directory or copy arithmetic/scheduler changes incidentally. Runtime images remove `/tensorfold`; final implementation must be represented by reproducible source patches, not an edit inside a running container.

Recipe changes belong in `scripts/config.sh`, `start.sh`/`stop.sh`, image identity and validation tooling. Proposed worker/vision metrics bind/port/token options are new configuration, not flags that already work today. Port forwarding/secret mounts and listener cleanup need to be covered on both start and stop paths.

## 8. Consumer, Prometheus and alerting work

### EngineMetrics

Extend the existing TensorFold adapter rather than invent a second monitor:

- Read cache reasons, refusals/failures/wait reasons, restore fallbacks, logical work rates, pool/session pressure, speculation and vision groups with labels preserved.
- Consume histogram buckets for p50/p90/p99; do not confuse request-average TPOT with true ITL or add aliases together.
- Use producer capability/freshness data; show unsupported, disabled, stale and active-zero states honestly.
- Add scoped worker/vision targets without making the head's responsiveness depend on them. Keep failure of one target local to that panel.
- Maintain clear legends: logical TP work versus physical rank resources, computed versus cached prompt work, and request time versus wall throughput.

### Prometheus

Ship an example configuration for the three jobs `tensorfold-api`, `tensorfold-rank`, and `tensorfold-vision`, plus optional independent host/hardware jobs. Default production scrape cadence is 15 seconds; qualification also exercises the existing TUI's shorter polling and simultaneous scrapes.

Recording rules cover output/compute/cache throughput, token cache efficiency, request failure/refusal rates, queue pressure, restore failure/fallback rate, pool availability, per-rank spill charged/budget fill, and histogram percentiles. Use counter resets correctly and leave zero-denominator ratios undefined; do not clamp an idle denominator into a fake measured cache hit rate.

Alerts should cover endpoint down, stale producer snapshot, stalled/no-progress engine, sustained queue pressure, request-failure bursts, restore fallback/error bursts, low actual disk free space, memory headroom/floor pressure and transport faults. Use bounded reason detail for diagnosis. A healthy metrics HTTP response is not a healthy loaded model.

Keep host RAM/disk and any NVIDIA metrics separate from engine-held bytes. Validate GB10 support before claiming GPU utilization coverage. Prometheus/Grafana deployment itself is not required inside the inference containers.

## 9. Qualification and acceptance

The API was unavailable during planning; none of these implementation gates is claimed passed.

### Test the real contracts

| Scenario | Required evidence |
| --- | --- |
| Normal text and Anthropic/OpenAI streaming/non-streaming | Usage matches logical token deltas; one model terminal outcome; timing observations have defined populations |
| Four active requests plus queued work where supported | Queue/running/state counts reconcile; wait reasons sum to waiting; no counter duplication across slots/ranks |
| Cold prompt, RAM resume, NVMe resume, shared prefix and rewritten history | Computed/restored/lost tokens remain distinct; physical I/O is not logical restored tokens; answers match baseline |
| Disk eviction, restart recovery, corrupt/truncated/missing file | Correct classified counters and recovery results; no successful-hit counter for a rejected restore; no leaked pending operation |
| Cancellation in queue/prefill/restore/decode and client disconnect | Exactly one terminal classification; reservations and active work return to valid state |
| Speculation on/off, copy drafts and DSpark | Verified/accepted/position/depth counts are consistent; token output unchanged; unsupported source groups absent rather than guessed |
| Whole prompts and prefill pieces; token recorder off/on | Same telemetry contract through actual serving wrappers; shared-forward time counted once |
| Vision/video, limits, sidecar timeout and text after vision | Correct image/frame/row and outcome counts; independent scrapes stay responsive; RPC framing and model behavior unchanged |
| Rank failure/transport fault in an isolated candidate run | Endpoint/staleness/error behavior is honest; no fabricated worker values or head scrape dependency on a failed collective |
| KV replicated and split modes | Logical capacity is not naively summed; physical counters are rank-local; free/reclaimable/promised have distinct semantics |
| Idle/loading/draining/parked/restart/reset | Missing gauges are absent, real zeros remain zero, counters/reset identity are coherent, scrapes never reset peaks |
| Authorization and malformed/parallel scrapes | Private access policy enforced, no credentials/input data exposed, bounded resource use and valid Prometheus output |

Permanent regressions should test consumer-visible behavior, transitions and invariants, not source strings, incidental labels, mere forwarding echoes or synthetic non-empty output. CPU fixtures/fault injection are necessary but do not replace the real candidate API smoke and model gate.

Adapt `tools/checklib.py`, `spill_check.py`, `kv_shard_check_e2e.py`, `selftest.py` and `PORT-VALIDATION.md` to the canonical 1.4.2 contracts. Their current rich `/health prompt_cache.spill` expectations and example host/container names are legacy. Required missing metrics are FAIL, not a convenient SKIP.

Reuse `tools/exact.py`, `bench.py`, `prompt_reuse.py`, `smoke.py` and vision/tool checks after those contract updates. Exactness receipts must use full server token-ID hashes (`token_sha256` when supplied, with full-length validation), not silently accept a shortened digest or text-only fallback as token exactness. Current `exact.py` reads `token_sha`; audit and update that boundary before relying on its receipts.

### Proposed promotion limits

These are proposed acceptance budgets, not measured results. Record baseline variance and approve any adjustment explicitly; never relax a failing threshold silently.

| Gate | Proposed limit |
| --- | --- |
| Output fidelity | Identical full token-ID hashes on deterministic baseline/candidate cases; no weak/text-only qualification |
| Decode throughput impact | At most 1% median regression on matched single- and four-stream cells, with enough alternating repetitions to distinguish noise |
| TTFT impact | At most 2% p95 regression on matched cold and resumed cases; report cache state and variance |
| Scrape responsiveness | p99 below 100 ms for a snapshot read on the management path at the agreed qualification load; no inference-dependent waits |
| Producer state | Fixed-size/bounded counters, histograms and snapshots; no new per-token allocation, global per-token metrics lock or GPU synchronization |
| Snapshot freshness | Target one-second publication where the producer control path can run; long nonpreemptible phases report their state/progress limits explicitly. Slower filesystem/headroom samples have timestamps and an agreed cadence; idle is not falsely stale |
| Series cardinality | Budget and enumerate the configured deployment's series before promotion; bounded by fixed features/ranks/slots/depth, never traffic volume |
| Required suite coverage | No unexplained SKIP, missing producer, fake fallback or unobserved endpoint in the required scenarios |

Do not report “no overhead” from one run. Capture scrape-off/on, TUI-only and full-suite scrape load at the same model/checkpoint/precision/configuration, with matched prompts and cache state. Keep model floors, context, pool, drafts and sampling settings unchanged during the comparison.

## 10. Deployment and rollback

1. Resolve the current readiness/baseline prerequisite and record the actual image, profile, model, assets and vision-code digests. Preserve recent failure logs.
2. Build the candidate with the existing build-only script and new telemetry patches. Preserve the old image on both nodes and transfer/verify the same candidate image and runtime assets on both ranks.
3. Fingerprint telemetry options, token-file identity without secrets, and sidecar code/assets in deployment identity. Updating the bind-mounted encoder must trigger a controlled sidecar restart and a distinct recorded identity.
4. Use spare paired hardware, or book an exclusive window on this pair. Do not co-load baseline and candidate models on the same GB10 nodes; the existing model already consumes most memory.
5. Capture baseline qualification receipts, drain and stop the owned pair cleanly, then run the candidate against isolated session/state paths. Never corrupt, delete or fill the production session store for fault tests.
6. Run CPU contracts, exactness, real API smoke, full telemetry/fault scenarios, performance/memory/security gates and current Prometheus parser checks. Use `promtool check metrics` on real scrapes when the tooling is available; tests alone are not proof.
7. Bring up the three scrape jobs, verify scope/label identity, exercise an actual model request and a vision request, and observe consumer panels and alerts. Do not infer rank-1 coverage from rank 0.
8. Promote only after explicit rollout approval. Restart both ranks coherently; no mixed-image or mixed-protocol pair. The telemetry upgrade must not alter model/checkpoint/session serialization formats.
9. Roll back by draining the candidate, restoring the recorded baseline image/profile/vision asset identity on both ranks, and checking real health and a canary answer. Preserve candidate receipts and logs; leave the production session data intact.

Do not raise memory limits, reduce safety floors, change speculation, suppress errors or add generation retries to make a metrics qualification pass. A pre-existing engine failure is separate work, not a telemetry exception.

## 11. Implementation deliverables and definition of done

The implementation should deliver:

- Reproducible, reviewed native telemetry patches after the existing series.
- Pool/session/spill/work/latency/speculation producers with documented scopes and failure semantics.
- Independent worker and vision HTTP exporters, private access configuration and bounded resource use.
- Updated recipe identity/start/stop handling, including bind-mounted vision asset identity.
- EngineMetrics panels, Prometheus scrape/rule/alert examples and current-contract qualification readers.
- Deterministic regressions plus real API/model/performance/security/rollback receipts.
- Updated README, API/metric catalogue, validation runbook and changelog for the actual implemented behavior.

“Full suite supported” means every applicable group above is connected to its real producer, exercised under the required conditions, exported without scope/double-counting errors, and usable by its consumers. A serializer with empty fields, head-only resource data presented as TP=2 coverage, or tests against a fake server alone does not meet that definition.

## References

- Active build and lifecycle: `zig/Dockerfile`, `scripts/config.sh`, `scripts/build-image-local.sh`, `start.sh`, `stop.sh`.
- Pinned [metrics exporter](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/server/metrics.zig), [load exporter](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/server/load_metrics.zig), [memory endpoint](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/server/memory_routes.zig), and [DeepSeek adapter](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/serve_engine.zig).
- Existing consumer/porting analysis: `/home/xraan/Development/src/EngineMetrics/docs/ENGINE-METRICS-PORTING.md` (1.2.5 provenance; apply the 1.4.2 corrections in this plan).
- Previous cache snapshot implementation: `/home/xraan/dockers/deepseek-v41-zig-pr65/engine/zig/zig/src`, especially `sessions_gpu.cacheStatus`, `LaneHost.publishCache`, `CacheStatus/CacheSource` and their serializers.
- Qualification helpers: `tools/PORT-VALIDATION.md`, `tools/exact.py`, `tools/bench.py`, `tools/checklib.py` and `tools/vision/vision_encoder.py`.
