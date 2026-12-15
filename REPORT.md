# TensorFold 1.4.2 telemetry implementation and rollout report

Date: 2026-12-15
Repository: `0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (branch `main-0rand`)
Scope: approved full telemetry suite for the Mia DeepSeek-V4.1-Flash-1214 two-Spark recipe. No ATC, no
upstream PR, no upstream submission. `scripts/local.sh`, memory floors, admission policy, model/wire formats and
arithmetic were not modified.

## 1. Current state

- Candidate image built and running on both Sparks plus the vision sidecar:
  - `tensorfold-dsv41:dsv41-mul1-tp2-5f8d35027422`
  - `sha256:e3a4b9777cdb6fce45336a91d889c688511ff33e5fc44a352d084bb206f70412`
- Preserved baseline image for rollback (verified on both Sparks):
  - `tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303`
  - `sha256:5f997fdb28a050e0a61edd527cedd2abb5b66b9e8cb687317455052b4af53eb2`
- Live pair: `dsv41-1214-mia-tf` (rank 0 and rank 1) and `dsv41-vision`, API on port `8100`,
  model `deepseek-v41-flash`.
- Live memory at inspection (14 session entries): head `MemAvailable` ~`0.67 GiB`, worker ~`2.73 GiB`; memguard
  active with the unchanged recipe floors (`0.03 GiB` / `0.02 GiB` hard), no new memguard kills. Earlier
  post-load qualification had ~`3.4 GiB` / `3.7 GiB` available before session entries accumulated.
- Receipts, raw scrapes, logs and helper scripts:
  `/home/xraan/.local/state/dsv41-tensorfold/qualification-20261215-candidate/`.
- SSD session/spill config is **active on both ranks** after restart: `TF_DSV41_SESSION_SLOTS=1`,
  `TF_DSV41_SESSIONS=1`, `TF_DSV41_SESSION_RAM_MIB=25`, `TF_DSV41_SESSION_DISK=/sessions`, 64 GiB budget,
  1024-token minimum. Both ranks report `sessions`/`spill` features `active`; `/sessions` is a writable NVMe mount
  with 31 recovered spill files per rank (`16,475,553,792` bytes stored, `16,338,161,064` charged). Live store:
  1 RAM entry (`12,559,536` bytes bounded), 1 NVMe resume (`392,096` tokens, `751,104,000` bytes read), 0 RAM
  resumes, 0 spill failures; current-process `spill_written_total=0` because the 31 files were recovered at start
  (see sections 10–14).

## 2. Native implementation (patches 0075–0079)

Native source worktree: `/home/xraan/.cache/dsv41-tensorfold/metrics-source`, branch `main-0rand`, baseline
patches `0001`–`0074` kept staged; telemetry edits left unstaged and exported as reproducible patches:

- `0075-telemetry-core-and-prometheus-contract.patch`
  - `core/telemetry.zig`: fixed-size cumulative histograms, bounded feature/phase/resource/session/spill values,
    producer snapshot ownership (`Cell`/`Source`), no backend pointers in published values.
  - `core/telemetry_prom.zig`: strict Prometheus text serializer (one family header, `+Inf` count, fixed ordering,
    zero `last_work` published explicitly).
  - `core/media_telemetry.zig`: native vision bridge counters, histograms, snapshot and renderer.
  - `core/request_telemetry.zig`: request-local timing/phase/committed-receipt state with fixed-size storage.
  - `core/lanes/spec_metrics.zig` + tests: draft-source population accounting, position/depth distributions,
    committed verification populations.
  - `engine_api` / `engine_stats` / `engine_status`: public telemetry exports and request/speculation stats hooks.
- `0076-lane-work-and-speculation-accounting.patch`
  - Lane work/piece/batch/row accounting, terminal outcome/cancellation publication, stream states, prompt fill
    progress, queue-phase support, deterministic request work boundaries.
  - Speculation instrumentation in core lanes/draft/target paths; all counters are fixed-size, no per-token global
    metric lock or allocation.
- `0077-session-pool-and-spill-telemetry.patch`
  - `sessions/session_metrics.zig` and session store/pool/RAM/disk/uring/job wiring: bounded RAM session bytes,
    entry counts, logical resumes, evictions/drops; per-rank spill budget/charged/stored/file bytes, writes/loads,
    active/pending work, classified failures, restore/write histograms, recovery outcomes, maintenance-cadence
    filesystem-free sample.
  - CPU tests for store telemetry and Linux spill/free-space behavior.
- `0078-server-request-latency-and-telemetry-export.patch`
  - Request/outcome/cancellation/work/prefill/tool/speculation Web metrics; ITL/chunk-interval/stream-write
    histograms; tool-call emission outcomes; `/v1/load` additive `telemetry` Snapshots and vision bridge JSON.
  - Server metrics rendering combines native Snapshot, request metrics, media telemetry and existing families;
    feature metadata emitted exactly once.
- `0079-deepseek-follower-tp-vision-and-build-wiring.patch`
  - DeepSeek snapshot producer (`metrics_snapshot.zig`): sessions/spill, graph, Engram, TP plan-link, resource
    sampling (1 s cache on producer thread), startup phases, feature states, vision status.
  - Head `serve_engine`: telemetry source, pool observer/census (reads actual `kv.pool` so `kv_pool_*` works even
    when sessions are disabled), logical-pool feature, host capacity/telemetry hooks.
  - Session logical resume publication on agreed restore.
  - Rank-1 follower exporter (`follower_metrics_http.zig`, probe, tests): bounded read-only HTTP, loopback/auth,
    `/metrics` and `/readyz`, worker-only listener.
  - `serve_cli` / `forward_follow` / TP plan-link instrumentation; raw TP rank/world parsing for follower startup.
  - Vision sidecar bridge instrumentation (`vision_sidecar.zig`, `video_sidecar.zig`, `openai.zig`): preparation,
    RPC, images/frames/rows, outcome classes without scrape-time GPU/RPC/FS calls.
  - Environment rules for metrics settings and build/test targets.

Patch verification: all `0001`–`0079` apply cleanly to a fresh checkout of
`83b5b7f186570f74066f31454b43f499d54a8628`, and the patched tree matches the native worktree source.
Native index still contains the 116 staged baseline files; no native commit/stage/reset was performed.

## 3. Recipe, lifecycle, security and identity

- `scripts/config.sh`: worker/vision metrics host/port/key settings, phase metrics toggle, metrics key identity in
  `prepared_state`, validation of ports/hosts/keys, vision Python asset fingerprint, mode-600 key generation and
  separation from API/TP credentials.
- `start.sh` / `stop.sh`: provision metrics-only key, copy disposable mode-600 key to worker, mount read-only only
  where needed, launch vision/worker metrics listeners, clean up worker key copy and sidecar on stop/rollback,
  never print key contents.
- `zig/Dockerfile`: metrics listeners default disabled/loopback inside image; no credentials in build args, image
  layers or ENV.
- `scripts/build-image-local.sh`: local-only candidate image build helper.
- `scripts/test_metrics_lifecycle.py`: 9 lifecycle tests covering key generation/separation, listener disablement,
  worker-only env, dry-run secret hygiene, failed-launch cleanup, stop cleanup, identity fingerprinting and partial
  marker prevention.
- Live identity: `prepared_state` matches the running candidate image; config staging for the session-restart will
  be reflected in the updated marker.

## 4. Observability and EngineMetrics

- `observability/prometheus.yml`: head/worker/vision scrape jobs, loopback management tunnels, bearer-file auth,
  bounded body/sample limits, no automatic metrics-open exposure.
- `observability/tensorfold.rules.yml`: 27 recording rules (logical throughput/cache efficiency, terminal errors,
  queue pressure, restore fallbacks, pool availability, speculation acceptance, ITL/TTFT/E2E/queue percentiles,
  spill fill/restore errors, TP waits, vision rates/latency).
- `observability/tensorfold.alerts.yml`: 17 alerts (endpoint down, missing rank/vision telemetry, stale producer,
  no progress, failed phase, queue/failure/fallback bursts, spill I/O/disk errors, memory/admission failures, TP
  faults, vision failures/no progress).
- `observability/optional-collectors.yml`: opt-in host/hardware collectors with GB10 unified-memory caveats.
- `promtool` 3.5.0 validation: `check rules` SUCCESS (27+17 rules); config syntax SUCCESS with temporary credential
  paths; live head/worker/vision scrapes parse cleanly. Remaining lint is the established `tensorfold:` colon
  prefix and one counter-suffix warning on `prefill_workset_revision`.
- EngineMetrics consumer (`/home/xraan/Development/src/EngineMetrics`): added TensorFold 1.4.2 data/engine/consumer
  support, porting document, tests; 21 tests pass.

## 5. Qualification tooling

- `tools/checklib.py`: strict canonical Prometheus parser, label/rank/auth checks, independent rank endpoints,
  additive Snapshot validation, receipt helpers; missing required metric is an error.
- `tools/exact.py`: full 64-hex `token_sha256`/legacy full-ID enforcement, no weak acceptance path.
- `tools/fake_server.py`: canonical head+worker `/metrics`, additive `/v1/load` Snapshot, real session `.tfs`
  fixtures, fault mutations, valid single-header Prometheus families, disk-floor simulation.
- `tools/spill_check.py`: canonical session/spill qualification phases (main, prerestart/postrestart,
  prekill/postkill, floor, drop, estimate).
- `tools/kv_shard_check_e2e.py`: canonical logical pool (`kv_pool_*`, `kv_capacity_mode`), session locality,
  concurrency, resume, idle, over-window checks.
- `tools/selftest.py`: CPU selftest of compile/kinds/metrics/exact/spill/pool (47 expectations).
- `tools/vision/vision_metrics.py`: CPU-only sidecar metrics listener and renderer with auth/bounds tests.
- `tools/PORT-VALIDATION.md`: updated canonical runbook, live status and blockers.

CPU qualification results:
- `python3 -I tools/selftest.py`: **PASS (47 expectations, 0 unmet)**.
- Recipe/qualification/vision unit tests: **40 tests OK**.
- EngineMetrics tests: **21 tests OK**.
- Native host tests: final combined run **55/55 steps, 37/37 tests**; `test-sessions` direct binary **58/58**
  (build target succeeded after rerun); final focused compile/test after live fixes:
  `compile-dsv41-server` success, `test-dsv41-telemetry-host` **5/5**, `test-dsv41-metrics-host` **1/1**.

## 6. Build and live rollout log

1. Pre-build capture: baseline image retained; session directories empty on both Sparks; memory floors and
   `scripts/local.sh` unchanged.
2. Candidate image built from patches `0001`–`0079` (final build ~14 min), copied to worker by `prepare.sh`, image
   identity verified identical on both nodes; AOT assets already present (`compiled: 0` for 139/139 cubins).
3. First candidate start attempt exposed rank-1 panic `unregistered strict environment parser` because
   `serve_cli.zig` read `TF_TP_RANK`/`TF_TP_WORLD` through the strict env registry. Fixed with raw TP parsing
   (`follower_metrics_http.parseTpU32`), added regression test, rebuilt image, retried.
4. Second candidate start succeeded; live scrape parsing exposed duplicate `telemetry_feature_info`
   `tool_emission`/`tool_execution`/`compute_execution` samples from `request_metrics.render` when metadata was
   already published. Fixed guard; rebuilt.
5. Live metrics also exposed missing `kv_pool_*` when sessions were off; pool census now reads `m.f.kv.?.pool`
   independently of sessions. Fixed, rebuilt, and started the final candidate image.
6. Final candidate startup: weight load `358.1s`, smoke reply `'391'` (2 tokens), server answered after `360s`.
   `start.sh` required the metrics key to exist before `prepare.sh`; after staging key/identity and updating marker,
   restarts skip redundant prepare.
7. Live qualification performed on final candidate; baseline image was then briefly started for comparison and
   candidate was restored. Final live candidate is `5f8d35027422`.

## 7. Live qualification results

Passed:
- **API smoke** (`tools/smoke.py`): 10 PASS / 2 INFO (health, plain reply, max_tokens, stop string, stream usage,
  tool call, tool round-trip, no special token leak, greedy repeat; thinking on/off info). Exit 0.
- **Vision live** (`vision-live.json`): image request returned `Red and blue.` in `2.90s`; metrics deltas:
  `vision_images_total +1`, `vision_rows_total +184`, `vision_encoder_requests_total{kind=image,outcome=ok} +1`,
  `vision_encode_seconds_count +1` (`sum 2.269s`); head `/v1/load` `vision_bridge` image counters updated.
- **KV** (`kv-receipt.json`): `limits` PASS (window `1048576`, logical pool `1572864`, mode `paged`); `pool` PASS
  (capacity `1572864`, available `1572864`, reclaimable `0`, promised `0`).
- **Telemetry parse/auth** (`live-capture*.txt`): head 654–655 samples / worker 76 samples parse under
  `checklib`; rank identities/world = 2; logical pool active; worker/vision metrics return 401 without/wrong key
  and 200 with key; head `/v1/load` has additive telemetry Snapshot; `vision_bridge` present.
- **Benchmarks** (`bench-decode.json`, `bench-prefill.json`): decode `58.2 tok/s`; multi-1 `52.5 tok/s`; multi-4
  aggregate `83.5 tok/s`; prefill-2048 `2357.7 tok/s`; needle-8k `CORRECT`; zero errors.
- **Prometheus/memory/security**: rules 27/17 SUCCESS; live scrapes parse; key files mode 600 on local/worker,
  read-only mounts, no secret in logs or container env; memory headroom ~2.9–3.6 GiB, memguard no new kills.
- **Rollback**: baseline image started and served; candidate restored successfully afterwards.

Observed failures / blockers:
1. **Session/spill enabled, not yet exercised.** After restart, both ranks report `sessions`/`spill` features
   `active` and `TF_DSV41_SESSION_SLOTS=1` is present. The live session store is this assistant session's KV cache
   and is currently RAM-resident (14 entries, 175.8 MiB bounded, 193.8 MiB KV, 13 RAM resumes); all spill counters
   are zero and `/sessions` rank directories are empty. NVMe spill/restore qualification (`spill_check`, KV
   resume/idle) still requires exceeding the 256 MiB RAM session budget or lowering `TF_DSV41_SESSION_RAM_MIB` on a
   restart; doing so will evict oldest snapshots of this session to SSD.
2. **Concurrent exactness nondeterminism (pre-existing).** KV concurrent check failed M3/M4; `exact.py` recorded
   31 cases with 0 transport errors but failed `solo_4 == conc_4`, `resume_2 cache hit`, `resume_3 cache hit`.
   Repeated concurrent M1/M3/M4 hashes vary run-to-run. Baseline image showed the same concurrent divergence and
   variation; sequential M3/M4 outputs matched candidate baseline exactly. This is a baseline/native behavior,
   not a telemetry patch regression, but concurrent exactness remains unqualified (including resume cache hits
   blocked by sessions off).
3. **Head metrics exposure:** `API_KEY=0` means head `/metrics` shares `0.0.0.0:8100` without auth. Worker/vision
   are loopback-only with bearer auth. Remote head scraping requires `API_KEY=1` or management-only ACL/ingress.
4. **Optional failure counters:** `allocation_failures_total` and `admission_failures_total` have no native
   producer; alert rules referencing them are inert (not fabricated zeros).
5. One non-fatal `promtool check metrics` lint warning: `tensorfold:prefill_workset_revision` is typed `counter`
   without `_total` suffix.

## 8. SSD session/spill restart config and live state

Restart performed with the staged config; no image rebuild, image transfer or AOT compilation was required:
- `scripts/config.sh`: `SESSION_SLOTS` defaults to `1` (override `SESSION_SLOTS=0` to disable) and passes
  `TF_DSV41_SESSION_SLOTS=$SESSION_SLOTS` through the shared engine env to both ranks and AOT environment.
- Existing `SESSIONS=1`, `SESSION_DISK_GIB=64`, `/sessions` mount and disk minimum remain in place.
- `prepared_state` includes the session setting; the local prepared marker was refreshed for the unchanged
  candidate image/assets, so the restart skipped image build, image copy and AOT work.
- Live containers are up on the candidate image with `TF_DSV41_SESSION_SLOTS=1` on both ranks; both ranks report
  `sessions`/`spill` features `active`. `/sessions` is mounted read-write on NVMe
  (`/dev/nvme0n1p2`, ~1.3 TB free) and contains rank subdirectories, currently empty because no spill has occurred.
- Rollback: set `SESSION_SLOTS=0` (or the previous image tag `c2340e605303` via `IMAGE=... PREPARE=0 ./start.sh restart`)
  and restart; baseline image remains preserved on both nodes. Multi-slot sessions remain hardware-unvalidated by
  native authors; watch memory headroom and latency.

## 9. Key artifacts and references

- Native patches: `zig/patches-upstream/0075-*.patch` … `0079-*.patch`.
- Observability: `observability/prometheus.yml`, `tensorfold.rules.yml`, `tensorfold.alerts.yml`,
  `optional-collectors.yml`.
- Qualification runbook: `tools/PORT-VALIDATION.md`; plan: `METRICS-UPGRADE-PLAN.md`;
  changelog: `CHANGELOG.md`; README updated with live status.
- Live receipts: `~/.local/state/dsv41-tensorfold/qualification-20261215-candidate/`
  (`qualification-summary.json`, `baseline.txt`, `candidate-image.txt`, `smoke.json`, `vision-live.json`,
  `kv-baseline.json`, `kv-receipt.json`, `exact-candidate.json`, `bench-decode.json`, `bench-prefill.json`,
  `baseline-concurrency.json`, `head_metrics.txt`, `worker_metrics_ok.txt`, `vision_metrics_ok.txt`,
  `head_load.json`, `live-capture*.txt`, `first-start-failure.txt`).
- EngineMetrics worktree: `/home/xraan/Development/src/EngineMetrics`.

## 10. Live SSD/session inspection (2026-12-15 14:00 UTC)

The restarted stack is serving this assistant session; the session entries are this conversation's KV cache.
Inspection was read-only (no restart, no synthetic load).

| Signal | Head (rank 0) | Worker (rank 1) |
|---|---:|---:|
| `telemetry_feature_info{feature="sessions"}` | `active` | `active` |
| `telemetry_feature_info{feature="spill"}` | `active` | `active` |
| `session_ram_entries` | `14` | `14` |
| `session_bounded_bytes` | `175,833,504` | `175,833,504` |
| `session_kv_bytes` | `193,835,520` | `193,835,520` |
| `session_resumes_total{tier="ram"}` | `13` | `13` |
| `session_resumes_total{tier="nvme"}` | `0` | `0` |
| `session_evictions_total` | `0` | `0` |
| `spill_budget_bytes` | `68,719,476,736` | `68,719,476,736` |
| `spill_entries` / `spill_written_total` / `spill_loaded_total` | `0 / 0 / 0` | `0 / 0 / 0` |
| `spill_charged_bytes` / `spill_stored_bytes` | `0 / 0` | `0 / 0` |
| `spill_disk_free_bytes` | `1,321,077,551,104` | `1,302,974,124,032` |
| `spill_write_failed_total` / `crc_failed_total` / `load_failed_total` / `load_unfit_total` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` |

Additional evidence:
- Both containers have `TF_DSV41_SESSION_SLOTS=1`, `TF_DSV41_SESSIONS=1`, `TF_DSV41_SESSION_DISK=/sessions`,
  `TF_DSV41_SESSION_DISK_GIB=64`, `TF_DSV41_SESSION_DISK_MIN=1024`, `TF_DSV41_SESSION_RAM_MIB=256`.
- `/sessions` is a read-write NVMe mount (`/dev/nvme0n1p2`, ~1.3 TB free on both nodes) with
  `/sessions/<compat>/rank0` and `/sessions/<compat>/rank1` present but empty.
- Head logs show 13 consecutive `resumed ... from RAM` lines for this session; no NVMe resume, spill, or error lines.
- `spill_disk_free_sample_timestamp_seconds` is from container startup because filesystem sampling runs on spill/trim
  maintenance, which has not occurred yet; it is not a failed scrape.
- The session store keeps 21 entries under the 256 MiB bounded-state budget (21 × 12,559,536 = 263,750,256 bytes);
  the 22nd entry crosses the budget and triggers the first eviction/park. Current count is 14, so ~8 more session
  entries/turns will exercise SSD spill naturally. A controlled spill test would evict oldest snapshots of this
  session to `/sessions`; it was not run during this read-only inspection.

Conclusion at 14:00 UTC: the SSD session tier was enabled, mounted, and healthy on both ranks, but no spill had
occurred yet because the live session fit in RAM. Later, before the 15:04 earlyoom kill, one spill file was written
(`/sessions/.../rank0|rank1/753b2c396062e5f4b6d42e0567537a46.tfs`, `77,889,536` bytes per rank). The restarted stack
recovered it at startup (`spill_recovery_total{outcome="recovered"}=1`, `spill_entries=1`, `spill_charged_bytes=73,462,808`,
`spill_stored_bytes=77,889,536`, `spill_loaded_bytes_total=159,744`), confirming the SSD write/recovery path works.
Current-process `spill_written_total=0` because the recovered file was written by the previous process.

## 11. Early OOM incident and final earlyoom disable (2026-12-15 15:04–15:19 UTC)

- At `15:04:24 UTC`, head `earlyoom[1710]` killed the serving process `tensorfold-dsv4` (PID `3226438`, VmRSS
  `4138 MiB`) after `MemAvailable` fell to `251 MiB` (`0.20%`), swap free `98.92%`. It sent `SIGTERM`; the process
  exited after `2.7s`. No kernel OOM-kill line was logged; `memguard` logged no kill (its floor was `0.03 GiB`).
- `earlyoom.service` was active and enabled on both nodes since `2026-12-07`; worker had no kill event. The stack
  containers were restarted at `15:06:39`/`15:06:50 UTC` and were healthy at inspection.
- `/etc/default/earlyoom` was changed on both nodes from `-M 262144,131072` (256 MiB / 128 MiB absolute) to
  `-m 1,1` (1% for both SIGTERM and SIGKILL), keeping `-r 3600 -p -s 100,100` and the existing
  `--prefer ^tensorfold` / `--avoid` regexes; earlyoom was restarted and logs confirmed
  `SIGTERM/SIGKILL when mem <= 1.00% and swap <= 100.00%`.
- The user then noted earlyoom's reported "free" memory (about `1.7 GiB`) was misleading because it accounts for
  reservations, making earlyoom unsuitable here. Per instruction, earlyoom was **disabled on both nodes**
  (`systemctl disable --now earlyoom`): final state is `inactive`/`disabled`, no earlyoom process running. The
  `/etc/default/earlyoom` `-m 1,1` file remains in place for reference; re-enabling would require
  `systemctl enable --now earlyoom`.

## 12. Second stack kill and 25 MiB SSD spill bound (2026-12-15 15:18–15:30 UTC)

- The stack was killed again at `15:18:35`/`15:18:37 UTC` after earlyoom had been disabled. Saved container logs
  (from `stop.sh` log archive) show the root cause:
  - Worker rank 1: `error: cublasLtMatmul: CUBLAS_STATUS_INTERNAL_ERROR (14)` at `14:18:32.547Z` (local `15:18:32`),
    followed by `rank 1: following rank 0 failed: CublasFailed`; worker exited with code `1`.
  - Head rank 0: `tp fail-fast: rank 0: rank 1 closed the fate channel (it failed, exited or was killed); exiting
    (70) in 1000 ms so every rank restarts`; head exited with code `70`.
  - No earlyoom kill line, no memguard kill line, no kernel OOM-kill line, no Docker `kill` event, and no
    `OOMKilled=true`; this was a cuBLASLt internal error on rank 1 causing fail-fast, not an OOM killer.
- The stack was restarted at `15:21:43`/`15:21:44 UTC` with `TF_DSV41_SESSION_RAM_MIB=256`, then restarted again
  after the 25 MiB bound was staged. The current containers (up ~7 minutes at verification) have
  `TF_DSV41_SESSION_RAM_MIB=25` on both ranks.
- Per instruction, the SSD spill bound was lowered to 25 MiB: `scripts/config.sh` defaults
  `SESSION_RAM_MIB="${SESSION_RAM_MIB:-25}"` (was `256`). `prepared_state` includes
  `sessions=$SESSIONS:$SESSION_SLOTS:$SESSION_DISK_GIB:$SESSION_RAM_MIB`; the prepared marker was refreshed and
  `DRY_RUN=1 ./start.sh` shows `TF_DSV41_SESSION_RAM_MIB=25` for both ranks and `Ready:` with no prepare step.
- With the bound at 25 MiB, at most two 12,559,536-byte session entries fit in RAM before the oldest is parked to
  SSD. The restarted pair verified this: 31 spill files recovered per rank, 1 NVMe resume, 1 RAM entry, no spill
  failures (see section 14).

## 13. Upstream MiaAI merge/rebase and cuBLAS investigation (2026-12-15)

- Fetched `mia` (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`) and `origin` (`ashhart/TensorFold`).
  MiaAI `main` advanced from our base `f740dc9` to `f0e2a37` with two commits from today:
  - `209f390` — lower default `FLOOR_GIB` / `FLOOR_HARD_GIB` / `SERVE_DIP_GIB` to `3.5 / 2.0 / 2.0` for 2M pool +
    vision.
  - `f0e2a37` — release vision CUDA cache after each request, lower `MEMGUARD_GIB` to `2.0`, add
    `VISION_ON_WORKER=1` worker vision sidecar support.
- Committed the telemetry work as `67f4daf` on `main-0rand`, preserved it at local backup branch
  `backup/main-0rand-pre-rebase`, and rebased it onto `mia/main` (`f0e2a37`) instead of cherry-picking. The rebased
  commit is `42ec205`; `main-0rand` history is now `f740dc9 -> 209f390 -> f0e2a37 -> 42ec205`. Not pushed.
- Resolved rebase conflicts in `CHANGELOG.md`, `start.sh`, `stop.sh`, and `tools/vision/vision_encoder.py`:
  - Kept both upstream vision-cache release/worker-vision changes and the telemetry metrics lifecycle.
  - `vision_encoder.py` now deletes per-image tensors and runs `gc.collect()` + `torch.cuda.empty_cache()` after
    each request while retaining per-image metrics timing, `vision_encode_seconds`, `vision_images_total`, and
    memory sampling.
  - `start.sh` supports `VISION_ON_WORKER=1` with worker vision metrics mount/key args, copies the worker metrics
    key when either worker metrics or worker vision metrics need it, and cleans worker vision on startup failure.
  - `stop.sh` removes vision containers on head and workers plus worker metrics key copies.
  - `scripts/config.sh` auto-merged upstream vision/floor/memguard defaults with our metrics/session settings;
    `prepared_state` now includes `VISION_ON_WORKER`; prepared marker refreshed.
- Verification after rebase: `bash -n` and `py_compile` pass; 40 lifecycle/exact/credential/vision unit tests pass;
  `tools/selftest.py` PASS (47 expectations); `DRY_RUN=1 ./start.sh` shows `Ready:` and
  `TF_DSV41_SESSION_RAM_MIB=25` for both ranks; `VISION_ON_WORKER=1 DRY_RUN=1 ./start.sh` shows the worker vision
  sidecar on `192.168.0.88:18950` with metrics `127.0.0.1:18951`. Live stack was not restarted and remains healthy.
- cuBLAS error upstream check:
  - MiaAI issues #36 (rank-0 cuBLASLt segfault on 1017) and #65 (`MissingTritonVariant` on 1017) were closed on
    2026-12-14 as part of the 1017-to-1214 transition; no open MiaAI issue or PR matches
    `CUBLAS_STATUS_INTERNAL_ERROR` / `CublasFailed` on 1214. Open MiaAI PRs are #164 (session slots config), #166
    (vision startup timeout/max effort/1017 text), and #167 (docs); none fixes the cuBLAS error.
  - TensorFold `origin/main` is at `5d8c861b3` (2026-12-15) with many recent commits, but no commit after our base
    `83b5b7f1` touches `zig/src/cuda/cublaslt.zig` or `zig/src/families/deepseek_v41/plain_blas.zig`, and no
    commit/issue/PR mentions `CUBLAS_STATUS_INTERNAL_ERROR` or `CublasFailed`. The closest recent dsv41 CUDA changes
    are `26fdc9d98` (release made mv pipelines on load failure), `37ae75b0c` (parallel shadow-slot draft tree
    verification), `d08b2d379` (bulk RoCE/MoE bounds), and `785edd3d3` (paired prompt rows); none is a cuBLAS fix.
  - Conclusion: no upstream fix for our rank-1 `CUBLAS_STATUS_INTERNAL_ERROR (14)` was found in current MiaAI main
    or TensorFold upstream. A new 1214 issue with our saved rank-1 log/error would be needed upstream.

## 14. Restart verification with 25 MiB spill bound (2026-12-15)

After the user restarted the pair, both ranks report `TF_DSV41_SESSION_SLOTS=1`, `TF_DSV41_SESSION_RAM_MIB=25`,
`TF_DSV41_SESSION_DISK=/sessions`, `TF_DSV41_SESSION_DISK_GIB=64`, `TF_DSV41_SESSION_DISK_MIN=1024`; containers
`dsv41-1214-mia-tf` and `dsv41-vision` were up ~7 minutes and `/health` returned `ok deepseek-v41-flash`.

| Signal | Head (rank 0) | Worker (rank 1) |
|---|---:|---:|
| `telemetry_feature_info{feature="sessions"}` / `spill` | `active` / `active` | `active` / `active` |
| `session_ram_entries` | `1` | `1` |
| `session_bounded_bytes` | `12,559,536` | `12,559,536` |
| `session_kv_bytes` | `846,369,280` | `846,369,280` |
| `session_resumes_total{tier="ram"}` / `{tier="nvme"}` | `0` / `1` | `0` / `1` |
| `session_evictions_total` | `0` | `0` |
| `spill_entries` | `31` | `31` |
| `spill_charged_bytes` / `spill_stored_bytes` | `16,338,161,064` / `16,475,553,792` | `16,338,161,064` / `16,475,553,792` |
| `spill_loaded_total` / `loaded_tokens_total` / `loaded_bytes_total` | `1` / `392,096` / `751,104,000` | `1` / `392,096` / `751,104,000` |
| `spill_written_total` | `0` | `0` |
| `spill_recovery_total{outcome="recovered"}` | `31` | `31` |
| `spill_*_failed_total` | all `0` | all `0` |
| `spill_disk_free_bytes` | `1,304,462,032,896` | `1,286,489,542,656` |

Evidence:
- `/sessions` contains 31 `.tfs` files per rank, ~`16G` total on each node; head logs say
  `sessions: reconciled 31 saved conversations from NVMe` and
  `sessions: slot 0 resumed 392096 of 472601 prompt tokens from NVMe`.
- `spill_written_total=0` in the current process because the 31 files were written by the previous process and
  recovered at startup; `spill_loaded_total=1` and `spill_loaded_bytes_total=751,104,000` prove a live NVMe restore.
- Current `MemAvailable`: head ~`1.87 GiB`, worker ~`2.83 GiB`; earlyoom is `inactive`/`disabled` on both nodes.
- Conclusion: the 25 MiB RAM bound is active, sessions spill/recover through the NVMe tier, and the restarted stack
  is healthy.

## 15. EngineMetrics live-rate, SSD and card-dashboard repair

Consumer work is in `~/Development/src/EngineMetrics`; full implementation and
verification details are in its `docs/ENGINE-METRICS-PORTING.md`, section 7.

- Removed the nine-page raw-text TensorFold view. One dashboard now uses the
  existing cards, two-column rows, pool/SSD fill bars and 120-second sparklines.
  Small terminals scroll the same cards rather than switching pages.
- PP/TG read server `/health.live` rates during requests. Completed-request
  counters remain a separate rate window and cannot masquerade as live rates;
  zero, missing, stale and process-reset cases retain their distinct meanings.
  Canonical nested `/v1/load.prefill_progress` supplies progress and guarded ETA.
- Main cache/SSD cards expose session RAM/bounded/KV bytes, RAM/NVMe resumes,
  charged versus stored SSD bytes, budgets/files, restore/write activity,
  histogram latencies, failures/recovery/free space and I/O sparklines.
  Optional worker/vision targets remain independently authenticated; worker
  physical metrics select rank 1 without duplicating head logical work.
- Latency/speculation, request/work/errors, graph/Engram/TP, resource/startup and
  capability summaries remain in cards. Missing metrics are not fabricated.
- Consumer regression suite: **20 tests PASS**. Actual curses CLI scenarios at
  **120×50** and **80×24** passed against controlled local HTTP telemetry:
  decode 80 tok/s with completed counters unchanged, prefill 1,800 tok/s,
  idle-zero precedence over a completion jump, visible RAM/SSD and authenticated
  worker/vision summaries, scrolling, reset/clear and clean quit. These scenario
  values are synthetic/replayed, not a new live GPU qualification.
- Captured native telemetry was rendered separately; bounds/reachability smoke
  covered **120×50**, **80×24**, **160×60**, **40×10** and **20×5**.
- At this dashboard-update inspection the local head API on port 8100 was
  unreachable and Docker listed no running head container, only the vision
  sidecar and unrelated services. Section 14's healthy/SSD evidence describes
  the earlier inspection. No stack restart, native build or serving-config
  change was performed for this consumer update.

