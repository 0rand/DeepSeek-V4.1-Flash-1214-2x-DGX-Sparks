# Patch 0148: keep device-drafted rounds when `top_k` is set

Date: 2026-12-25
Source: [MiaAI-Lab PR #334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) (commit `4f20587`), independently confirmed in [issue #335](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/335).
Branch: `main-0rand-custom` @ `ce13b9a` (parent `0404ad0`).
Image: `tensorfold-dsv41:dsv41-mul1-tp2-b725e65a01c7` (ID on head: see `docker images`; 142 patches = 135 upstream + `9001`–`9007`).
Engine pin unchanged: `TF_REF=83b5b7f186570f74066f31454b43f499d54a8628`, Zig 0.17.0.

## What was wrong

Patch `0131` (PR #262) allowed requests with `1 <= top_k <= 64` to use the device "full" proposal round in `tryLaunch` and `devLaunchRound`, passing that `top_k` to the kernel. The third copy of the admission condition, in `takeDevice`, still required `top_k == 0` (from patch `0047`). So for every `top_k` in 1–64 the engine launched a full draft round, dropped it (`device_dropped`), and ran `devLaunchRound` again — every speculative round computed twice.

Our stack's `scripts/local.sh` sets `SERVE_EXTRA="--temperature 0.4 --top-p 0.95 --top-k 20 --min-p 0"`, so **every default request hit this**. Requests with `top_k=65` (or >64) are the unaffected control, matching issue #335's table.

## Integration

Only PR #334's last commit (`0148`) was taken; its first two commits are Mia's `SESSION_REWIND` (#316 / patch `0138`), which our build does not carry and does not need. The extracted patch file is byte-identical to upstream's `0148-dsv41-0148-keep-a-device-drafted-round-with-top-k.patch` (75 lines).

Pre-image verification on clean `TF_REF` + our 141 patches:
- `zig/src/families/deepseek_v41/dspark_slots_device.zig` = `8ccca80c91a70d0b5403aa02d305e5e8b4f5cc16` (exact pre-image hash in patch `0148`)
- `zig/src/families/deepseek_v41/slot_drafts_test.zig` = `2181ac5ef6bd081f2661a057642276a8b7c76833` (exact pre-image hash)
- `git apply --check` passed; Docker build applied **142/142 patches, 0 rejects**.

The fix adds `drewWith(p, top_p, fp)` and calls it from `takeDevice`, comparing the ask's `top_k` against the launched round's `full_params[j].top_k` alongside seed, temperature (bitcast), resolved `top_p` (bitcast), `sampled`, and `min_p`. It also adds a host regression test covering `top_k` 0, 1, 20, 64 and mismatches.

## Host tests (Cave, Zig 0.17.0)

`zig build test-dsv41-device-host` runner reports a pre-existing stdout-protocol failure caused by the fork test printing `rank 1: loaded, following rank 0`; running the emitted test binary directly gives the real result:

| Build | Result |
| --- | --- |
| 141 patches (before) | **360 passed, 1 skipped, 0 failed** |
| 142 patches (+0148) | **361 passed, 1 skipped, 0 failed** — new test `slot_drafts_test.test.a round launched from the device pick is taken for the sampling it drew with, top_k included, and for no other` OK |

## Live A/B (2x DGX Spark, 8 slots, 4M pool, micachi 2.8 bpw, vision on worker)

Fixed-seed (`seed=42`), `temperature=1`, `top_p=0.95` (server default), thinking off, 600 tokens, single stream, sequential requests via `~/dsv41-ab-sample.py`. `ms_per_round = decode * 1000 / rounds` from `done chatcmpl` lines.

| Case | Baseline (`7bc1131d96d3`) | Fixed (`b725e65a01c7`) | Change |
| --- | --: | --: | --: |
| prose `top_k=20` (2 reps) | 33.305 / 33.414 (mean **33.360**) | 31.393 / 30.545 (mean **30.969**) | **-7.2%** |
| prose `top_k=65` control (2 reps) | 29.919 / 29.898 (mean **29.909**) | 30.566 / 30.943 (mean **30.755**) | +2.8% (boot variance) |
| prose `top_k=1` | 34.609 | 32.014 | **-7.5%** |
| prose `top_k=64` | 33.370 | 30.556 | **-8.4%** |
| code `top_k=20` | 36.156 | 33.678 | **-6.9%** |
| code `top_k=65` control | 33.246 | 34.039 | +2.4% (boot variance) |

Within-boot penalty ratio `prose_tk20 / prose_tk65`: **1.115 (+11.5%)** before → **1.007 (+0.7%)** after — the double-draft penalty is eliminated, consistent with PR #334 (-9.3%) and issue #335 (~10%).

**Reply hashes (`sha=`) identical between baseline and fixed for all 8 cases**, including `3aba03108678` (prose tk20/64/65), `28bb14c4b640` (prose tk1), `264264ef4194` (code tk20), `4386b3b8bd7a` (code tk65). No output change.

Rank-0 shutdown `slot drafts:` counter:
- Baseline (`20261225-164039-rank0.log.gz`): `972 speculative rounds started from the device pick, 87491 unused`
- Fixed (`20261225-172743-rank0.log.gz`): `2367 speculative rounds started from the device pick, 0 unused`

## Build / boot

- `./scripts/prepare.sh`: 142/142 patches, 0 rejects; AOT census unchanged (158,753 prefill / 205,470 image programs); assets 529 MiB; `Preparation complete!`; image synced identically to worker.
- `./start.sh`: server ready in 105 s on first boot; health 200, `vision ok`, `model=deepseek-v41-flash`.
- Known v1.6.1 restart race (`AddressInUse` on rank 1) recurred on immediate stop→start; recovered with `stop.sh` → `sleep 60` → `./start.sh` (ready in 160 s). Stack left live on `b725e65a01c7`.