# Patch 0148 — Full integration & A/B report

**Date:** 2026-12-25
**Author:** Aegathe
**Stack:** 2× NVIDIA DGX Spark (GB10, 128 GB unified each), dual-rail 200 GbE ConnectX-7 RoCEv2, DeepSeek-V4.1-Flash-1214 EXL3 mul1 2.8 bpw, TensorFold `dsv41-serve` TP=2
**Upstream sources:** [MiaAI-Lab PR #334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) (commit `4f20587`, authored by volfco / Claude Opus 5.6) and independent confirmation in [issue #335](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/335) (ekenberg, who traced the origin to patch `0131` / PR #262).
**Our commits:** `ce13b9a` (patch 0148), `a3c25c6` (README + report) on `0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` branch `main-0rand-custom`; kit README `c099050`.
**Images:** before `tensorfold-dsv41:dsv41-mul1-tp2-7bc1131d96d3` (141 patches) → after `tensorfold-dsv41:dsv41-mul1-tp2-b725e65a01c7` (142 patches). Engine pin unchanged: `TF_REF=83b5b7f186570f74066f31454b43f499d54a8628`, Zig 0.17.0, `sm_121`.

---

## 1. Executive summary

PR #334 and issue #335 independently found the same stale admission condition: patch `0131` enabled device-launched "full" speculative draft rounds for requests with `1 <= top_k <= 64`, but `takeDevice` still required `top_k == 0` (written by patch `0047`). Every such round was launched from the GPU's pick, rejected, and launched a second time via `devLaunchRound` — roughly doubling that draft pass.

Our launcher's `scripts/local.sh` sets `SERVE_EXTRA="--temperature 0.4 --top-p 0.95 --top-k 20 --min-p 0"`, so **every default request on our stack hit this defect**. We integrated only PR #334's final commit (patch `0148`, 75 lines), leaving its bundled `SESSION_REWIND` commits (#316 / patch `0138`) out; the patch applied byte-identically to our tree with zero conflicts.

Live fixed-seed A/B on our two Sparks: `top_k=20` prose **33.36 → 30.97 ms/round (-7.2%)**, code **36.16 → 33.68 ms/round (-6.9%)**, `top_k=1` **-7.5%**, `top_k=64` **-8.4%**; unaffected `top_k=65` controls unchanged within boot variance. Within-boot penalty ratio (`tk20 / tk65`) collapsed from **1.115 (+11.5%)** to **1.007 (+0.7%)**. All 8 fixed-seed reply hashes (`sha=`) were identical before and after. Rank-0 shutdown counter went from `972 speculative rounds started from the device pick, 87491 unused` to `2367 ... , 0 unused`. Stack is live on `b725e65a01c7`.

---

## 2. Root cause — three copies of one condition

`zig/src/families/deepseek_v41/dspark_slots_device.zig` has three places that gate the device "full" proposal path:

1. **`tryLaunch`** (line ~195) — decides whether to start a device round:
   ```zig
   if (!am.sampled or !(si.temperature > 0.0) or si.top_k > 64 or
       (si.top_k > 0 and !d.fullNucReady()) or si.min_p > 0.0) { use_full = false; break; }
   fparams[j] = .{ .seed = ..., .temp = ..., .top_p = resolveTopP(true, si.top_p),
                   .sampled = 1, .top_k = @intCast(si.top_k) };
   ```
2. **`devLaunchRound`** (line ~407) — fallback host-side launch, same condition.
3. **`takeDevice`** (line ~338, written by patch `0047`) — decides whether the already-launched round may be consumed:
   ```zig
   if (dl.full) {
       if (!a.params.sampled or a.params.top_k != 0 or a.params.min_p > 0.0 or
           a.params.seed != dl.full_params[j].seed or ... ) ok = false;
   }
   if (!ok) { x.dstats.device_dropped += 1; return false; }
   ```

Patch `0131` (PR #262) updated places 1 and 2 but missed place 3. So for `top_k` 1–64, `begin` calls `takeDevice`, gets `false`, increments `device_dropped`, and falls through to `devLaunchRound` — computing the same full round twice. Requests with `top_k=0`, `top_k>64`, `top_p`-only, or `temperature=0` never hit this.

**Patch `0148`** replaces the stale check with a helper that compares the ask against what the round actually drew with:

```zig
pub fn drewWith(p: dspark.Params, top_p: f64, fp: dsv41_kernels.sampling.Functions.FullSlotParam) bool {
    return p.sampled and p.min_p <= 0.0 and fp.top_k >= 0 and
        p.top_k == @as(u32, @intCast(fp.top_k)) and p.seed == fp.seed and
        @as(u64, @bitCast(p.temperature)) == @as(u64, @bitCast(fp.temp)) and
        @as(u64, @bitCast(top_p)) == @as(u64, @bitCast(fp.top_p));
}
```

`takeDevice` now calls `if (!drewWith(a.params, resolveTopP(true, a.params.top_p), dl.full_params[j])) ok = false;`. Bitcast comparisons on floats are intentional — exact bit equality with the launched round's parameters, matching seed/temperature/top_p handling already in place. The patch also adds `slot_drafts_test.zig` regression test `"a round launched from the device pick is taken for the sampling it drew with, top_k included, and for no other"` covering `top_k` 0, 1, 20, 64 and mismatches in `top_k`, seed, temperature, `min_p`, `sampled`, and `top_p`.

---

## 3. Integration & pre-image verification

PR #334's diff contains three commits: `61522cf` (SESSION_REWIND, patch `0138`, 793 lines), `937dbe8` (renumber to 0138), and `4f20587` (patch `0148`, 75 lines). Our v1.6.1 + `9007` build does not carry #316 and does not need it, so we extracted only the `0148` patch file from the PR diff (stripping exactly one leading `+` per content line, verifying 75 lines against `@@ -0,0 +1,75 @@`).

Before touching the fork, we replayed clean `ashhart/TensorFold@83b5b7f1` + our 141 patches in `LC_ALL=C` glob order and checked blob hashes against patch `0148`'s `index` pre-images:

| File | Our tree | Patch `0148` pre-image | Match |
| --- | --- | --- | --- |
| `dspark_slots_device.zig` | `8ccca80c91a70d0b5403aa02d305e5e8b4f5cc16` | `8ccca80c` | ✅ |
| `slot_drafts_test.zig` | `2181ac5ef6bd081f2661a057642276a8b7c76833` | `2181ac5e` | ✅ |

`git apply --check 0148-...patch` passed. This proves the upstream patch applies byte-identically without carrying its sibling commits. Committed as `ce13b9a` with the exact upstream filename `zig/patches-upstream/0148-dsv41-0148-keep-a-device-drafted-round-with-top-k.patch`; `image_hash()` hashes all patch files, so the image tag changed automatically from `7bc1131d96d3` to `b725e65a01c7`. Env rule tuple unchanged (`{133, 78, 48, 57}`) — no config/env knobs touched.

---

## 4. Host tests (Cave, Zig 0.17.0)

Full patch set applied to a scratch `TF_REF` checkout; `~/opt/zig/zig build test-dsv41-device-host` emits a test binary. The build runner reports failure because the fork test prints `rank 1: loaded, following rank 0` to stdout (breaking the runner's protocol) — this happens both before and after the patch. Running the emitted binary directly gives authoritative counts:

| Patch set | Result |
| --- | --- |
| 141 patches (baseline) | **360 passed, 1 skipped, 0 failed** |
| 142 patches (+0148) | **361 passed, 1 skipped, 0 failed** |

New test confirmed: `333/362 slot_drafts_test.test.a round launched from the device pick is taken for the sampling it drew with, top_k included, and for no other...OK`.

---

## 5. Live A/B protocol & raw data

**Configuration:** `PORT=8100`, `SERVE_EXTRA="--temperature 0.4 --top-p 0.95 --top-k 20 --min-p 0"`, `PARALLEL=8`, `POOL_TOKENS=4194304` (4M), `KV_SPLIT=0`, `SESSION_DISK=1`, `VISION_ON_WORKER=1`, micachi 2.8 bpw pack, 1M context. Single stream, sequential requests, `temperature=1.0`, `seed=42`, `max_tokens=600`, `chat_template_kwargs={"enable_thinking": false}`, explicit `top_k` per case. Prose prompt: *"Write a detailed essay of about 500 words on the history of the bicycle."* Code prompt: *"Write a Python implementation of a lock-free ring buffer with a single producer and single consumer, including full docstrings, type annotations, and a small test harness. Do not use threading locks."*

Because the server default is `--top-k 20`, omitting `top_k` does **not** produce an unaffected arm. Following issue #335, the control is `top_k=65` (>64, never enters the device full-round path).

Metric: `ms_per_round = decode * 1000 / rounds` from `done chatcmpl` lines — the stable speculative-decode latency unit. `tok/s` below is derived as `tokens / decode`.

### Raw measurements (8 requests per arm)

| Arm | Case | `top_k` | rounds | decode (s) | ms/round | tok/s (derived) | `sha` |
| --- | --- | --: | --: | --: | --: | --: | --- |
| baseline | prose_tk20 | 20 | 321 | 10.691 | 33.305 | 56.1 | `3aba03108678` |
| baseline | prose_tk65 | 65 | 332 | 9.933 | 29.919 | 60.4 | `3aba03108678` |
| baseline | code_tk20 | 20 | 243 | 8.786 | 36.156 | 68.3 | `264264ef4194` |
| baseline | code_tk65 | 65 | 228 | 7.580 | 33.246 | 79.2 | `4386b3b8bd7a` |
| baseline | prose_tk1 | 1 | 279 | 9.656 | 34.609 | 62.1 | `28bb14c4b640` |
| baseline | prose_tk64 | 64 | 324 | 10.812 | 33.370 | 55.5 | `3aba03108678` |
| baseline | prose_tk20 (rep) | 20 | 321 | 10.726 | 33.414 | 55.9 | `3aba03108678` |
| baseline | prose_tk65 (rep) | 65 | 332 | 9.926 | 29.898 | 60.4 | `3aba03108678` |
| fixed0148 | prose_tk20 | 20 | 323 | 10.140 | 31.393 | 59.2 | `3aba03108678` |
| fixed0148 | prose_tk65 | 65 | 332 | 10.148 | 30.566 | 59.1 | `3aba03108678` |
| fixed0148 | code_tk20 | 20 | 242 | 8.150 | 33.678 | 73.6 | `264264ef4194` |
| fixed0148 | code_tk65 | 65 | 229 | 7.795 | 34.039 | 77.0 | `4386b3b8bd7a` |
| fixed0148 | prose_tk1 | 1 | 280 | 8.964 | 32.014 | 66.9 | `28bb14c4b640` |
| fixed0148 | prose_tk64 | 64 | 324 | 9.900 | 30.556 | 60.6 | `3aba03108678` |
| fixed0148 | prose_tk20 (rep) | 20 | 321 | 9.805 | 30.545 | 61.2 | `3aba03108678` |
| fixed0148 | prose_tk65 (rep) | 65 | 332 | 10.273 | 30.943 | 58.4 | `3aba03108678` |

### Summary

| Case | Baseline mean ms/round | Fixed mean ms/round | Change |
| --- | --: | --: | --: |
| prose `top_k=20` (2 reps) | 33.360 | 30.969 | **-7.2%** |
| prose `top_k=65` control (2 reps) | 29.909 | 30.755 | +2.8% (boot variance) |
| prose `top_k=1` | 34.609 | 32.014 | **-7.5%** |
| prose `top_k=64` | 33.370 | 30.556 | **-8.4%** |
| code `top_k=20` | 36.156 | 33.678 | **-6.9%** |
| code `top_k=65` control | 33.246 | 34.039 | +2.4% (boot variance) |

Boot-level clock/thermal state shifts absolute ms/round by ~2–3% between starts. The within-boot penalty ratio isolates the patch effect:

| Boot | `prose_tk20 / prose_tk65` | `code_tk20 / code_tk65` |
| --- | --: | --: |
| baseline (`7bc1131d96d3`) | **1.115 (+11.5%)** | **1.088 (+8.8%)** |
| fixed (`b725e65a01c7`) | **1.007 (+0.7%)** | **0.989 (-1.1%)** |

The double-draft penalty is eliminated, consistent with PR #334's -9.3% (2 streams, `top_k=20`) and issue #335's 36.4 → 32.7 ms/round prose / 48.3 → 44.0 code on a different pack and 8-slot config.

**Output identity:** all 8 `sha=` values match between baseline and fixed for identical prompts and seed — including prose `3aba03108678` across `top_k` 20/64/65, prose `28bb14c4b640` for `top_k=1`, code `264264ef4194` for `top_k=20`, and code `4386b3b8bd7a` for `top_k=65`. No sampling or reply change.

### Shutdown `slot drafts:` counter

| Boot | Rank-0 log | Line |
| --- | --- | --- |
| baseline | `20261225-164039-rank0.log.gz` | `972 speculative rounds started from the device pick, 87491 unused` |
| fixed | `20261225-172743-rank0.log.gz` | `2367 speculative rounds started from the device pick, 0 unused` |

The baseline log covers ~4 hours of serving traffic; the fixed boot covers our A/B requests only. The decisive number is `0 unused` — launched device rounds are now consumed rather than dropped and re-run.

---

## 6. Build, boot & operational notes

- `./scripts/prepare.sh`: **142/142 patches applied, 0 rejects**; AOT census unchanged (158,753 prefill programs / 130 variants, 205,470 image programs / 131 variants); assets 529 MiB; `Preparation complete!`; image synced identically to worker.
- First `./start.sh`: ready in **105 s**, `/health` 200 (`status ok`, `vision ok`, `model=deepseek-v41-flash`).
- **Known v1.6.1 restart race recurred:** immediate stop→start hit `FAIL tf-dsv41 follow: AddressInUse` on rank 1. Recovered with the documented `./stop.sh` → `sleep 60` → `./start.sh` (ready in 160 s). Not a regression from 0148.
- **SSH operational pitfall:** piping a long `prepare.sh` through `tee` over SSH dies of SIGPIPE when the foreground timeout drops the connection. Launch detached (`nohup setsid ... > log 2>&1 < /dev/null &`) and poll separately.
- Final state: stack live on `tensorfold-dsv41:dsv41-mul1-tp2-b725e65a01c7`, health 200, idle.

---

## 7. Rollback & caveats

**Rollback:** `git checkout 0404ad0` on `main-0rand-custom` (removes patch `0148`), then `./scripts/prepare.sh && ./stop.sh && sleep 60 && ./start.sh` — old image `tensorfold-dsv41:dsv41-mul1-tp2-7bc1131d96d3` is still on disk on both Sparks. Or simply switch `IMAGE` to the old tag if no config changed.

**Not exercised:** `PARALLEL=1`, `KV_SPLIT=0` vs split, other quantization packs, and multiple concurrent streams with different `top_k` values in one round. PR #334's own testing reported `test-dsv41-draft` (6) and `test-dsv41-forward` (5) failures and two `load_ledger_test` / `catalog_test` / `launch_bounds_test` failures that predate this patch (documented in `TEST-REPORT-v161.md`). We did not re-run those suites here; our host test evidence is `test-dsv41-device-host` plus the live A/B.

**Sampler note:** the A/B sampler's `parse()` regex initially used `(\w+)=` and silently dropped `tok/s` (slash in key); fixed to `([\w/]+)=`. The reported latency numbers use `decode`/`rounds` and were unaffected; `tok/s` in this report is derived from `tokens / decode`.