# TensorFold v1.5.2 build test results

Date: 2026-12-20
Repository: `0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`, branch `main-0rand`
Merge commit under test: `7dda887227333d780c65d80c3137d070d3b23332`
Image: `tensorfold-dsv41:dsv41-mul1-tp2-dcb0d15f0d2e`
Image digest: `sha256:8e024bd5147a368b1490a466524053788f075791afc2533746a8b369bf068d77`

## Configuration under test

- Two DGX Sparks, TP=2, `KV_SPLIT=1`, `PARALLEL=8`.
- Active pool: `POOL_TOKENS=8388608` (8M split).
- Active SSD floor: `SESSION_DISK_MIN=1024` — `config.sh` hardcoded it; the `SESSION_DISK_MIN=16384` in `local.sh` was never wired through.
- Default reclaim transport: `ENGINE_NCCL_TRIM=1`; both ranks logged `NCCL_PROTO=Simple` and `NET/IB (8 connections)`.
- Vision sidecar on the worker: `VISION_ON_WORKER=1`, `VISION_WARMUP=1`, `VISION_PRELOAD=0`, `--idle-unload-s 60`.
- Rollback branch: `backup/pre-v152-merge-f77a239`.
- Active-config backup: `scripts/local.sh.bak-pre-8m-20261220`.

## Build and patch verification

| Check | Result |
| --- | --- |
| Upstream patch layer | 117 upstream patches + `9001`–`9006` = **123 total** |
| Fresh `TF_REF` replay | **123/123 applied, 0 rejects** |
| New `011x` patches | Byte-identical to `mia/main` |
| Telemetry patches | Unchanged; `9001`–`9006` sort last |
| Env rule tuple | **`{125, 76, 45, 56}`**, unchanged |
| Fresh-cache env test | **4/4 steps, 31/31 tests passed** |
| Negative control | Wrong value failed **30/31**; restoration passed **31/31** |
| `test_scripts.py` | **127/127** with the test-only `:8888` shim |
| Systemd tests | **6 OK, 3 skipped** |
| Vision malloc tests | **10 OK** |
| Vision cache tests | **8 OK** |
| Fleet doctor tests | **5 OK** |
| Vision warmup tests | **6 OK** |
| Image processor tests | **4 OK** |
| CUDA host tests | **686/686** |
| State tests | **5/5** |
| Lane API tests | **1185/1187**; same two `load_ledger_test` failures as pre-merge |

Lane API attribution controls: pristine `mia/main` **1176/1176**, pre-merge `f77a239` **1183/1185**, and merged no-`9006` **1183/1185**, with the same two failures. This merge introduced no new failure set.

## Performance results

Corrected `llama-benchy` runs used the local model tokenizer and cached corpus. The earlier short-prefill `bench.py` run is excluded from acceptance.

### Single-stream prefill and decode

| Shape | Concurrency | Prefill throughput | Decode throughput | TTFR |
| --- | ---: | ---: | ---: | ---: |
| pp8192 / tg1024 | 1 | **2,347.59 tok/s** | **76.99 tok/s** | **3,503.97 ms** |

The two measured prefill values were 2,352.10 and 2,343.08 tok/s; the two decode values were 63.34 and 90.64 tok/s.

### Multi-concurrency decode

pp64 / tg1024, exact generation length, two measured runs per shape after one discarded warmup.

| Concurrency | Aggregate decode (tok/s) | Per-request decode (tok/s) | Result |
| ---: | ---: | ---: | --- |
| 1 | **63.11** | 63.11 | 0 request failures |
| 2 | **88.87** | 46.99 | 0 request failures |
| 4 | **119.17** | 32.88 | 0 request failures |
| 8 | **145.36** | 19.59 | 0 request failures |

A same-image `ENGINE_NCCL_TRIM=0` boot was started for transport investigation but abandoned before a trim-off benchmark. No trim-off throughput claim is made.

## Memory reclaim and RAM timeline

The prior v1.5.0 4M boot had **3.25 GiB head / 2.51 GiB worker** available. The v1.5.2 4M default-trim boot reported **7.0 / 6.9 GiB**, an approximate **+3.75 / +4.39 GiB per rank**. These are our boot-time measurements, not Mia's numbers. The requested 8M pool is now active; further growth requires a fresh measurement.

Media/RAM samples from the 8M configuration:

| Phase | Head `MemAvailable` | Worker `MemAvailable` | Head rank Docker | Worker rank Docker | Vision sidecar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2.920 GiB | 2.947 GiB | 2.036 GiB | 1.946 GiB | 298.7 MiB |
| Immediately after request | 3.399 GiB | 1.070 GiB | 2.161 GiB | 2.028 GiB | 1.04 GiB |
| Two minutes after | 2.846 GiB | 2.224 GiB | 2.161 GiB | 2.029 GiB | 830.7 MiB |

During the request, head `MemAvailable` ranged from **2.448 to 2.956 GiB**, worker `MemAvailable` from **0.898 to 2.929 GiB**, and vision sidecar memory peaked at **1.041 GiB**. Worker available memory recovered **1.153 GiB** from the post-request low over the following two minutes; it remained **0.723 GiB below baseline**.

The current 8M boot log reports **3115 boot buffers packed in one mapping**. The earlier 4M boot reported 3119; the count is pool-specific, not a failure invariant.

## Media processing result

- Input: **10 images and 2 `.mov` videos** from `~/Pictures/Screenshots`.
- Decoded media total: **20,002,452 bytes**; request body: **26,671,001 bytes**.
- HTTP status: **200**.
- Prompt tokens: **25,370**; completion tokens: **32**; total tokens: **25,402**.
- Prefill: **10.56 s**; time to first token: **30.78 s**; decode window: **0.624 s**.
- `finish_reason=length` is expected from the 32-token test limit, not a request failure.

The request succeeded through the vision sidecar. However, `/v1/models` still advertises `video=false` and `max_videos_per_request=null`; this discovery-metadata discrepancy remains open and is not evidence of native CUDA video support.

## Verification evidence

Focused ad-hoc verification passed with terminal evidence:

```text
verification_evidence: {
  "status": "passed",
  "kind": "ad_hoc",
  "scope": "targeted"
}
```

- Bash entrypoint: `hermes-verify-v152-final.sh` (OS temp dir)
- Requested-path copy: `hermes-verify-v152-final.sh` (OS temp dir)
- Log: `~/.hermes/cache/scratch/hermes-verify-v152-final.log`
- Result: **AD-HOC VERIFICATION PASS — focused checks only; not a suite-green claim.**

Raw benchmark and RAM artifacts are retained on Uno under `~/.hermes/profiles/aegathe/cache/scratch/tensorfold-v152/`.

## Open items

1. `/v1/models` video discovery metadata does not match the successful sidecar media request.
2. The two known `load_ledger_test` failures remain fork-layer related; they are not introduced by v1.5.2.
3. Do not infer additional KV-pool headroom from the 4M reclaim comparison; measure again before any further pool increase.
