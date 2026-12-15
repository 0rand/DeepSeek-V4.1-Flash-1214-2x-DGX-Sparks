# Port validation on the Sparks: canonical 1.4.2 telemetry

This runbook targets the TensorFold 1.4.2 native `/metrics` contract. Retired
`/health` `prompt_cache`/`kv_shard` shapes and weak truncated token hashes are
not accepted: every required producer metric is mandatory, a missing metric is
a `FAIL`, and reply equality uses the full 64-hex `tensorfold.token_sha256`
(packed little-endian committed token IDs; the public decimal-ID `token_sha`
remains unchanged).

## Endpoints and credentials

| Surface | Default endpoint | Notes |
| --- | --- | --- |
| Head API | `http://127.0.0.1:8888` | Existing API; `/metrics` and `/v1/metrics` are the canonical Prometheus scrape |
| Head diagnostics | `http://127.0.0.1:8888/v1/load`, `/v1/memory` | Additive `telemetry` Snapshot on live head; not a second scrape target |
| Worker follower | `http://127.0.0.1:8101/metrics` (inside container) | Rank-1 local counters/resources; no cluster request double counts. Default loopback binding: tunnel it (`ssh -L 8101:127.0.0.1:8101 <worker>`) or expose `TF_METRICS_HOST` on a private address |
| Vision sidecar | `http://127.0.0.1:18951/metrics` (inside container) | Owned by `tools/vision/vision_encoder.py`; does not take the encode lock or run inference |

Metrics-only auth is optional when a listener is loopback-only and required
when it is non-loopback. `start.sh` provisions a mode-600 key at
`METRICS_KEY_FILE` (`~/.local/state/dsv41-tensorfold/metrics-key`) with
`TF_METRICS_KEY_FILE` / `VISION_METRICS_KEY_FILE` overrides; it never reuses
the API key or TP rank secret, and never prints key contents. Set
`TF_METRICS_PORT=0` or `VISION_METRICS_PORT=0` to disable a listener.

Relevant recipe settings: `TF_METRICS_HOST` (`127.0.0.1`), `TF_METRICS_PORT`
(`8101`), `VISION_METRICS_HOST` (`127.0.0.1`), `VISION_METRICS_PORT` (`18951`),
`METRICS_KEY_FILE`, `TF_METRICS_KEY_FILE`, `VISION_METRICS_KEY_FILE`,
`TENSORFOLD_PHASE_METRICS` (`1`). `scripts/local.sh` is deliberately untouched.

Use `API_KEY` / `API_KEY_FILE` for the head API and `--metrics-key-file` for
rank metrics endpoints. Qualification tools expect explicit `--worker-metrics-url`
(or `--rank-url 1=URL`) and a key when the follower requires one; they do not
infer rank identity from the head scrape.

## Tools

| Tool | Purpose | Invocation |
| --- | --- | --- |
| `checklib.py` | Canonical `/metrics` parser and client; strict label/rank/auth checks; additive Snapshot validation; receipt helpers | library |
| `exact.py` | Exact-token comparison and recording; full 64-hex `token_sha256` only | `record`, `compare`, `like` |
| `spill_check.py` | NVMe session tier: eviction, dual-rank restore, corruption/truncation/missing rank, cancel, files/bytes, recovery, floor, estimate, drop | `record`, `run`, `estimate`, `drop` |
| `kv_shard_check_e2e.py` | Canonical logical KV pool (`kv_pool_*`, `kv_capacity_mode`), split/replicated session locality, concurrent exact replies, RAM/NVMe resume, idle, optional over-window | `record`, `run` |
| `fake_server.py` | Scripted canonical head + worker `/metrics` and additive `/v1/load` Snapshot with real session-file fixtures and fault mutations | `--port P`, `--worker-port P`, `--spill-dir DIR`, `--mutate FAULT` |
| `selftest.py` | CPU-only end-to-end coverage of compile, kinds, metrics, exact, spill and pool tools against the fake | `python3 -I tools/selftest.py [--keep]` |
| `vision/vision_encoder.py` | Vision/video sidecar with stop/restart and bounded metrics HTTP listener | `--metrics-port`, `--metrics-host`, `--metrics-key-file`; tests in `tools/vision/test_vision_metrics.py` |
| `vision/vision_metrics.py` | Sidecar-local counters/histograms and Prometheus renderer | library |

`bench.py`, `smoke.py`, `prompt_reuse.py`, `needle.py` and `toolcheck.py` remain
API-level checks and do not depend on retired metric families. Legacy
`resume_bench.py`, `prefix_fanout.py` and `prefill_yield_check.py` still refer to
retired `/health prompt_cache`/`kv_shard` fields and are not part of canonical
1.4.2 qualification.

## CPU qualification (no GPU, no model)

```bash
python3 -I tools/selftest.py --keep
python3 -m unittest tools/test_checklib_credentials.py tools/test_exact_contract.py \
  scripts/test_metrics_lifecycle.py tools/vision/test_vision_metrics.py -v
promtool check config observability/prometheus.yml
promtool check rules observability/tensorfold.rules.yml observability/tensorfold.alerts.yml
```

`promtool check config` requires the collector-side credential files referenced by
`observability/prometheus.yml` to exist (use temporary copies for a syntax-only
check). `promtool check metrics < scrape` parses the canonical exposition; lint
warnings about the established `tensorfold:` colon prefix are expected, while
duplicate TYPE lines, malformed samples or non-finite values are real failures.

`selftest.py` expects every phase to pass. In particular it verifies missing
spill/pool/session groups, wrong rank identity, short or malformed token hashes,
corrupt/missing/truncated disk points, floor refusal, cancel, dual restore,
KV pool limits, concurrency and resume. Any missing metric must remain a FAIL.

## Live qualification order

Do not start or restart the serving pair casually: the memory watchdog and
the existing `0.25 GiB` hard floor are safety controls. Use a coordinated
baseline/candidate rollout, preserve the baseline image and session stores, and
record every receipt.

1. **Preflight identity and security.** Confirm image digest, patch range,
   listener ports, key ownership/separator, and that `scripts/local.sh`, memory
   floors and admission policy are unchanged. Check that `/metrics` is
   loopback/authenticated and never exposes keys or prompts.
2. **Readiness and baseline parity.** After the pair is ready, capture
   `/v1/models`, `/health`, `/metrics`, `/v1/load` (`telemetry`), worker
   `/metrics`, and vision `/metrics`. Record endpoint codes and key scope.
3. **Exactness and API surface.** Run `tools/exact.py record`/`compare` with
   full `token_sha256`, plus `tools/smoke.py`, `tools/toolcheck.py`,
   `tools/needle.py`, vision encoding, and a real streaming chat/concurrency
   check. Every required feature state must be present.
4. **Session/KV/spill.** Run `kv_shard_check_e2e.py` with `--worker-metrics-url`
   and the expected pool size. Run `spill_check.py record` followed by
   `run --phase main`, then restart steps around `prerestart`/`postrestart`
   and `prekill`/`postkill`, `drop`, and floor/`estimate` with real session
   files. Check `session_*`, `spill_*`, `kv_pool_*` and request/work counters
   across ranks without double-counted logical work.
5. **Fault and alert validation.** Exercise missing rank, corrupt/truncated
   spill points, cancel during restore, disk-free floor, stalled/no-progress
   state, and malformed requests. Verify Prometheus alerts fire and clear
   without resetting metrics; validate observability files with `promtool`.
6. **Performance and memory.** Compare candidate against baseline with
   `bench.py` (prefill/decode/multi/needle) and capture process/host memory,
   disk-free bytes and headroom before/after. Telemetry must not add per-token
   locks/allocations or scrape-time GPU/CUDA/RPC/FS calls. Do not raise memory
   limits or lower floors to pass.
7. **Rollback.** Stop the candidate only with the documented procedure, keep
   the baseline image and session data, restart baseline if any gate fails,
   and save logs/receipts for both sides.

## Receipt expectations

Every run saves the command, configuration, image digest, endpoint/rank
identity, and raw metric snapshots. A healthy `/metrics` HTTP response is not
proof that the model is healthy or loaded. Missing producers fail; do not
fabricate zero observations or consult retired `/health prompt_cache` objects.

## Live candidate status (2026-12-15)

Candidate `tensorfold-dsv41:dsv41-mul1-tp2-5f8d35027422`
(`sha256:e3a4b977...`) is live with baseline
`tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303` preserved for rollback. Receipts
and raw scrapes are in
`~/.local/state/dsv41-tensorfold/qualification-20261215-candidate/`.
Passed: startup/readiness, API smoke, vision encode + metrics delta, KV pool and
limits, auth 401 without/wrong key and 200 with key, canonical parse of head and
worker scrapes, Prometheus rule/config checks, decode/multi/prefill/needle
benchmarks, and sequential baseline parity.

Open gates/blockers:

- **Sessions/spill enabled but not yet exercised.** The pair has been restarted with
  `TF_DSV41_SESSION_SLOTS=1`; both ranks report `sessions`/`spill` active and `/sessions` is mounted on NVMe.
  Live session entries are this assistant session's KV cache and remain RAM-resident (14 entries, 175.8 MiB
  bounded, 193.8 MiB KV, 13 RAM resumes); all spill counters are zero and `/sessions` rank directories are empty.
  NVMe spill/restore qualification (`spill_check`, KV resume/idle) still requires exceeding the 256 MiB RAM
  session budget or lowering `TF_DSV41_SESSION_RAM_MIB` on a restart; doing so evicts oldest snapshots of this
  session to SSD. Multi-slot session mode remains hardware-unvalidated.
- **Concurrent exactness nondeterminism is pre-existing.** Concurrent requests
  differ from solo outputs and vary run-to-run on both candidate and baseline;
  sequential prompts match baseline exactly. Treat as a baseline issue, not a
  telemetry regression.
- **Head metrics exposure.** `API_KEY=0` leaves `0.0.0.0:8100/metrics` open;
  worker/vision listeners are loopback with mode-600 bearer files. Enable API
  key auth or a management ACL/ingress before remote scrape exposure.
- **Optional failure counters.** `allocation_failures_total` and
  `admission_failures_total` have no native producer yet; rules referencing
  them stay silent rather than receiving fabricated zeros.
