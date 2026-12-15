#!/usr/bin/env python3
"""End-to-end checks of the NVMe session tier against canonical native telemetry.

The tool uses only tensorfold: session/spill/request families from /metrics, the additive
/v1/load Snapshot for readiness, and full server token_sha256 hashes for reply equality.
No retired /health prompt_cache object is consulted or reconstructed.

    spill_check.py record --out spill-base.json
    spill_check.py run --baseline spill-base.json --phase main --rank0-dir D --rank1-dir D \
        --worker-metrics-url http://127.0.0.1:8101
    ... restarts between prerestart/postrestart and prekill/postkill ...
    spill_check.py drop --state S.json --rank1-dir D
    spill_check.py estimate --baseline spill-base.json --item F1

Main checks: evict, corrupt-block, corrupt-small, truncate-block, truncate-small,
remove-small, cancel, dual-restore, sizes, settled.  Every required counter is
mandatory: a missing producer is a FAIL, not a fabricated zero or legacy alias.
"""
import argparse
import base64
import concurrent.futures
import json
import os
import secrets
import struct
import sys
import threading
import time
import subprocess
import zlib

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checklib as C  # noqa: E402

Q_SEED = "Summarize the text above in one sentence."
Q_HIT = "List the three most frequent words in the text above."
ITEM_TOKENS = 16000
PHASES = {
    "main": ["E1", "CB", "CS", "TB", "TS", "RS", "X1", "D1", "D2", "P1"],
    "prerestart": ["R1", "MM", "P2"], "postrestart": ["R1", "MM", "P2"],
    "prekill": ["K1", "K2"], "postkill": ["K1", "K2"],
    "floor": ["F1"],
}
CHECK_ITEM = {"evict": "E1", "corrupt-block": "CB", "corrupt-small": "CS", "truncate-block": "TB",
              "truncate-small": "TS", "remove-small": "RS", "cancel": "X1", "dual-restore": "D1", "pictures": "P1"}
MAIN_CHECKS = ["evict", "corrupt-block", "corrupt-small", "truncate-block", "truncate-small", "remove-small",
               "cancel", "dual-restore", "sizes", "settled"]
BLOCK_TOKENS = 2048
BYTES_PER_POSITION = 890
SMALL_STATE_BYTES = 6684672
KEEP_WINDOW = 128
DECODER = "DEC"
FAIL_FIELDS = ("spill_crc_failed_total", "spill_load_failed_total", "spill_load_unfit_total", "spill_write_failed_total")


def items(a, sizes):
    it = {n: ITEM_TOKENS for ph in PHASES.values() for n in ph}
    it.update({"X1": a.cancel_tokens, "D1": a.dual_tokens, "D2": a.dual_tokens, "K2": a.kill_tokens,
               "F1": a.floor_tokens})
    for z in sizes:
        it[f"Z{z}"] = z
    it[DECODER] = 400
    return it


def doc(salt, name, tokens, seed):
    return f"[ref {salt}-{name}]\n" + C.words(C.words_for(tokens), seed + sum(map(ord, name)) * 7919)


def png(w, h, pixel):
    raw = b"".join(b"\0" + b"".join(bytes(pixel(x, y)) for x in range(w)) for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def picture(name):
    k = sum(map(ord, name))
    col, cx = ((k * 37) % 256, (k * 91) % 256, (k * 53) % 256), 16 + k % 32
    img = png(64, 64, lambda x, y: col if (x - cx) ** 2 + (y - 32) ** 2 < 300 else (255, 255, 255))
    return "data:image/png;base64," + base64.b64encode(img).decode()


def msgs(salt, name, tokens, seed, q):
    if name.startswith("P"):
        return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture(name)}},
                                             {"type": "text", "text": doc(salt, name, tokens, seed) + "\n\n" + q}]}]
    if name == DECODER:
        return [{"role": "user", "content": f"[ref {salt}-dec] Write a long, detailed story about a lighthouse keeper "
                                            "who finds a map. Do not stop early."}]
    return [{"role": "user", "content": doc(salt, name, tokens, seed) + "\n\n" + q}]


def estimate(tokens: int, bytes_per_position: int = BYTES_PER_POSITION, small: int = SMALL_STATE_BYTES) -> dict:
    at = max(0, (tokens - KEEP_WINDOW) // BLOCK_TOKENS * BLOCK_TOKENS)
    blocks = at // BLOCK_TOKENS
    return {"tokens": tokens, "at": at, "blocks": blocks,
            "need_bytes": at * bytes_per_position + small + 4 * at + 256 + 80 * blocks}


def load_state(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def save_state(path, st):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(st, f, indent=1, sort_keys=True)


def rank_dir(a, r):
    d = getattr(a, f"rank{r}_dir")
    return C.RankDir(d, getattr(a, f"rank{r}_shell"), a.sudo, r) if d else None


def all_ranks(d, minimum=0):
    return bool(d) and min(d.values()) >= minimum


def rank_sum(d):
    return sum(d.values())


def drop(a) -> int:
    st = load_state(a.state)
    files = (st.get("files", {}).get(a.item) or {}).get("1") or {}
    sessions = sorted(p for p in files if C.kind_of(p) == "session")
    d = rank_dir(a, 1)
    if d is None or not sessions:
        C.log(f"drop: {'no --rank1-dir' if d is None else f'no session file of {a.item} on rank 1 in {a.state}'}")
        st["dropped"] = {"item": a.item, "error": "nothing to drop"}
        save_state(a.state, st)
        return 1
    try:
        info = d.run("remove", path=sessions[-1])
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        C.log(f"drop: {e}")
        st["dropped"] = {"item": a.item, "error": str(e)}
        save_state(a.state, st)
        return 1
    st["dropped"] = dict(info, item=a.item, rank=1, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    save_state(a.state, st)
    C.log(f"drop: removed rank 1's {sessions[-1]} ({a.item})")
    return 0


def estimate_cmd(a) -> int:
    m = json.load(open(a.baseline))["meta"]
    e = estimate(int(m["items"][a.item]), a.bytes_per_position, a.small_state_bytes)
    print(e["need_bytes"] if a.bytes else json.dumps(e))
    return 0


def record(a) -> int:
    srv = C.Server(a.url, a.model, a.timeout, a.seed)
    if not srv.alive():
        C.log(f"record: the server at {srv.url} is not healthy: {srv.health()}")
        return 2
    salt = a.salt or secrets.token_hex(6)
    sizes = [int(x) for x in a.sizes.split(",") if x]
    its = items(a, sizes)
    rows = {}
    for name, tokens in its.items():
        if name == DECODER:
            rows[name] = {"seed": srv.chat(msgs(salt, name, tokens, a.seed, ""), a.decoder_tokens)}
        else:
            rows[name] = {"seed": srv.chat(msgs(salt, name, tokens, a.seed, Q_SEED), a.max_tokens),
                          "hit": srv.chat(msgs(salt, name, tokens, a.seed, Q_HIT), a.max_tokens)}
        r = rows[name]["seed"]
        C.log(f"  {name}: " + (r.get("error") or f"prompt={r['prompt_tokens']} out={r['completion_tokens']} "
                                                  f"sha={(r['token_sha'] or '')[:12]}({r['token_sha_source']}) {r['seconds']}s"))
    errors = [n for n, r in rows.items() if any("error" in x for x in r.values())]
    weak = [n for n, r in rows.items() if any(x.get("token_sha_source") != "server" for x in r.values() if "error" not in x)]
    doc_ = {"meta": {"tool": "spill_check", "schema": 2, "salt": salt, "seed": a.seed, "model": a.model, "url": srv.url,
                     "max_tokens": a.max_tokens, "decoder_tokens": a.decoder_tokens, "items": its, "sizes": sizes,
                     "label": a.label, "weak": weak, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "health": srv.health()}, "rows": rows}
    with open(a.out, "w") as f:
        json.dump(doc_, f, indent=1, sort_keys=True)
    if weak:
        C.log(f"ERROR: no full server token_sha256 for {weak}: a weak baseline cannot qualify")
    C.log(f"wrote {a.out}: {len(rows)} items, errors {errors}")
    return 1 if errors or weak else 0


class Run:
    def __init__(self, a):
        self.a = a
        self.base = json.load(open(a.baseline))
        m = self.base["meta"]
        self.salt, self.seed, self.its = m["salt"], m["seed"], m["items"]
        self.srv = C.Server(a.url, m["model"] if not a.model_given else a.model, a.timeout, self.seed)
        self.mt, self.dt = m["max_tokens"], m["decoder_tokens"]
        self.rc = C.Receipt("spill_check", {"phase": a.phase, "url": self.srv.url, "baseline": a.baseline,
                                            "salt": self.salt, "label": a.label})
        self.ranks = {}
        if a.rank0_dir:
            self.ranks[0] = C.RankDir(a.rank0_dir, a.rank0_shell, a.sudo, 0)
        if a.rank1_dir:
            self.ranks[1] = C.RankDir(a.rank1_dir, a.rank1_shell, a.sudo, 1)
        self.files = {}
        self.before_files = {}

    def m(self, name, q):
        return msgs(self.salt, name, self.its[name], self.seed, q)

    def hit(self, name):
        return self.srv.chat(self.m(name, Q_HIT), self.mt)

    def same(self, name, kind, row):
        return C.same_reply(self.base["rows"][name][kind], row)

    def c(self):
        return self.srv.counters()

    def deltas(self, c0, c1, names):
        return {name: C.rank_deltas(c0, c1, name) for name in names}

    def wait_commit(self, before, n=1):
        def ok():
            c = self.c()
            try:
                d = C.rank_deltas(before, c, "spill_written_total")
                pending = C.rank_values(c, "spill_writes_pending")
            except C.TelemetryError:
                return None
            return c if d and min(d.values()) >= n and pending and max(pending.values()) == 0 else None
        got = C.wait_until(ok, self.a.commit_timeout, 0.5)
        return C.rank_deltas(before, got, "spill_written_total") if got else {}

    def seed_item(self, name):
        before = {r: d.list() for r, d in self.ranks.items()}
        self.before_files[name] = before
        c0 = self.c()
        row = self.srv.chat(self.m(name, Q_SEED), self.mt)
        ok, detail = self.same(name, "seed", row)
        committed = self.wait_commit(c0)
        self.files[name] = {r: d.new_files(before[r]) for r, d in self.ranks.items()}
        entries = C.rank_deltas(c0, self.c(), "spill_entries") if self.files[name] and any(self.files[name].values()) else {}
        self.rc.check(f"seed {name} == baseline", ok and all_ranks(committed, 1),
                      f"{detail}; committed={committed or 'none'}; entries={entries}; "
                      f"files={ {r: len(f) for r, f in self.files[name].items()} }",
                      row=row, committed=committed, entries=entries)
        return committed

    def ensure_disk(self, names):
        ev = self.evict()
        self.rc.doc.setdefault("eviction", ev)
        for name in names:
            missing = {r: len(self.files.get(name, {}).get(r) or {}) for r in self.ranks}
            if not all_ranks(missing, 1):
                self.rc.add(f"seed {name} persisted", "FAIL", f"no disk session file after seed: {missing}",
                            files=self.files.get(name, {}))
        return ev

    def committed_everywhere(self, committed):
        return all_ranks(committed, 1)

    def evict(self, exclude_fill=0):
        c0 = self.c()
        ram = C.rank_values(c0, "session_ram_entries")
        target = min(ram.values()) if ram else None
        sent = 0
        evicted = {}
        while sent < self.a.max_fillers:
            name = f"fill-{secrets.token_hex(4)}"
            r = self.srv.chat([{"role": "user", "content": doc(self.salt + "-f", name, self.a.filler_tokens, self.seed)
                                + "\n\n" + Q_SEED}], 8)
            sent += 1
            if "error" in r:
                C.log(f"  filler {sent}: {r['error']}")
            c = self.c()
            try:
                evicted = C.rank_deltas(c0, c, "session_evictions_total")
            except C.TelemetryError:
                evicted = {}
                break
            if target is not None and target >= 0 and all_ranks(evicted, target):
                break
        complete = target is None or all_ranks(evicted, target)
        C.wait_until(lambda: (lambda p: p and max(p.values()) == 0)(C.rank_values(self.c(), "spill_writes_pending")),
                     self.a.commit_timeout, 0.2)
        C.log(f"  eviction: {sent} fillers of {self.a.filler_tokens} tokens, evicted {evicted} (RAM entries before: {ram})")
        return {"fillers": sent, "evicted": evicted, "ram_entries_before": ram, "complete": complete}

    def disk_hit(self, name, check, extra=None):
        c0 = self.c()
        row = self.hit(name)
        c1 = self.c()
        ok, detail = self.same(name, "hit", row)
        try:
            d = self.deltas(c0, c1, ["spill_loaded_total", "spill_loaded_tokens_total", "spill_loaded_bytes_total"] + list(FAIL_FIELDS))
        except C.TelemetryError as e:
            return self.rc.add(check, "FAIL", f"missing required spill counter: {e}", row=row)
        loaded = d["spill_loaded_total"]
        tokens = d["spill_loaded_tokens_total"]
        from_disk = all_ranks(loaded, 1) and all_ranks(tokens, 1)
        why = [] if from_disk else [f"not a logical disk restore (loaded={loaded}, tokens={tokens})"]
        if not ok:
            why.append(detail)
        self.rc.check(check, from_disk and ok, "; ".join(why) or
                      f"restored from disk (loaded={loaded}, tokens={tokens}), {detail}",
                      row=row, deltas=d, **(extra or {}))
        return from_disk and ok

    def fault(self, check, name, rank, kind, op):
        d_ = self.ranks.get(rank)
        if d_ is None:
            return self.rc.add(check, "SKIP", f"no directory for rank {rank} (--rank{rank}-dir)")
        files = self.files.get(name, {}).get(rank) or {}
        sessions = sorted(p for p in files if C.kind_of(p) == "session")
        if not sessions:
            return self.rc.add(check, "FAIL", f"no session file of {name} on rank {rank} (files: {sorted(files)[:8]})")
        path = sessions[-1]
        try:
            info = d_.run(op, path=path)
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:
            return self.rc.add(check, "FAIL", f"could not {op} {path} on rank {rank}: {e}")
        c0 = self.c()
        row = self.hit(name)
        c1 = self.c()
        ok, detail = self.same(name, "hit", row)
        try:
            d = self.deltas(c0, c1, ["spill_loaded_total"] + list(FAIL_FIELDS))
        except C.TelemetryError as e:
            return self.rc.add(check, "FAIL", f"missing required spill counter: {e}", row=row)
        loaded = d["spill_loaded_total"]
        fail_sum = sum(rank_sum(d[f]) for f in FAIL_FIELDS)
        no_hit = not loaded or all(v == 0 for v in loaded.values())
        good = ok and no_hit and fail_sum >= 1
        why = []
        if not no_hit:
            why.append(f"a rejected point incremented loaded_total {loaded}")
        if fail_sum < 1:
            why.append("no classified failure counter moved")
        if not ok:
            why.append(detail)
        self.rc.check(check, good, "; ".join(why) or
                      f"{op} rank {rank} {path}: classified failure ({ {k: v for k, v in d.items() if any(v.values())} }), {detail}",
                      fault=dict(info, rank=rank, op=op), row=row, deltas=d)

    def cancel(self):
        name = "X1"
        c0 = self.c()
        cancelled0 = C.sample(c0, "requests_finished_total", outcome="cancelled")
        ev = threading.Event()
        box = {}
        th = threading.Thread(target=lambda: box.update(row=self.srv.stream(self.m(name, Q_HIT), self.mt, cancel=ev)))
        th.start()

        def begun():
            c = self.c()
            active = C.rank_values(c, "spill_restores_active")
            return (active and max(active.values()) >= 1) or not th.is_alive()
        seen = C.wait_until(begun, self.a.cancel_wait, 0.02)
        active_before = th.is_alive()
        if active_before and self.a.cancel_delay:
            time.sleep(self.a.cancel_delay)
        ev.set()
        th.join(60)

        def quiet():
            c = self.c()
            active = C.rank_values(c, "spill_restores_active")
            return c if active is not None and active and max(active.values()) == 0 else None
        settled = C.wait_until(quiet, 120, 0.2)
        alive = self.srv.alive()
        c1 = self.c()
        cancelled1 = C.sample(c1, "requests_finished_total", outcome="cancelled")
        again = self.hit(name)
        ok, detail = self.same(name, "hit", again)
        data = dict(cancelled_delta=cancelled1 - cancelled0, active_at_cancel_before=active_before,
                    cancelled_row=box.get("row") or {}, again=again, restore_seen=bool(seen))
        if not alive or not settled:
            return self.rc.add("cancel", "FAIL", f"server alive={alive}, restore still active={not settled}", **data)
        if not ok:
            return self.rc.add("cancel", "FAIL", f"request after cancel: {detail}", **data)
        if cancelled1 - cancelled0 < 1:
            return self.rc.add("cancel", "FAIL", "cancelled engine request was not counted at its terminal transition", **data)
        if not (active_before and box.get("row", {}).get("cancelled")):
            return self.rc.add("cancel", "SKIP", "not exercised: restore finished before client cancellation", **data)
        self.rc.add("cancel", "PASS", f"restore cancelled mid-flight, terminal cancellation +1, active back to 0; "
                    f"the same request again: {detail}", **data)

    def dual(self):
        c0 = self.c()
        first = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(3) as ex:
            dec = ex.submit(self.srv.stream, self.m(DECODER, ""), self.dt, None, False, None, first)
            first.wait(self.a.timeout)
            t0 = time.monotonic()
            f1, f2 = ex.submit(self.hit, "D1"), ex.submit(self.hit, "D2")
            r1, r2 = f1.result(), f2.result()
            restores_s = time.monotonic() - t0
            rd = dec.result()
        c1 = self.c()
        try:
            loaded = C.rank_deltas(c0, c1, "spill_loaded_total")
        except C.TelemetryError as e:
            return self.rc.add("dual-restore", "FAIL", f"missing spill_loaded_total: {e}")
        ok1, d1 = self.same("D1", "hit", r1)
        ok2, d2 = self.same("D2", "hit", r2)
        okd, dd = C.same_reply(self.base["rows"][DECODER]["seed"], rd)
        both = all_ranks(loaded, 2)
        why = [] if both else [f"not both logical disk restores (loaded={loaded})"]
        why += [f"D1: {d1}"] if not ok1 else []
        why += [f"D2: {d2}"] if not ok2 else []
        why += [f"decoder: {dd}"] if not okd else []
        gap = rd.get("max_gap")
        over = self.a.max_gap and gap is not None and gap > self.a.max_gap
        if over:
            why.append(f"decoder worst inter-token gap {gap}s > --max-gap {self.a.max_gap}")
        self.rc.check("dual-restore", not why, "; ".join(why) or
                      f"both restored from disk in {restores_s:.2f}s while decoding; decoder == baseline ({dd}); "
                      f"worst inter-token gap {gap}s", d1=r1, d2=r2, decoder=rd,
                      loaded=loaded, restores_seconds=round(restores_s, 3))

    def sizes(self):
        names = [n for n in self.its if n.startswith("Z")]
        if not names:
            return self.rc.add("sizes", "SKIP", "the baseline has no --sizes items")
        out, bad = [], []
        for n in names:
            c0 = self.c()
            row = self.srv.stream(self.m(n, Q_HIT), self.mt)
            c1 = self.c()
            ok, detail = C.same_reply(self.base["rows"][n]["hit"], row)
            try:
                loaded = C.rank_deltas(c0, c1, "spill_loaded_total")
            except C.TelemetryError:
                loaded = {}
            cold = self.base["rows"][n]["seed"].get("seconds")
            from_disk = all_ranks(loaded, 1)
            out.append({"item": n, "tokens": self.its[n], "prompt_tokens": row.get("prompt_tokens"),
                        "restore_ttft": row.get("ttft"), "baseline_cold_seconds": cold, "from_disk": from_disk,
                        "cached_tokens": row.get("cached_tokens"), "equal": ok, "loaded": loaded})
            C.log(f"  {n}: ttft {row.get('ttft')}s from_disk={from_disk} (baseline cold {cold}s) {detail}")
            if not ok:
                bad.append(f"{n}: {detail}")
            elif not from_disk and self.its[n] >= self.a.spill_min_tokens + 2048 + 128:
                bad.append(f"{n}: not restored from disk (loaded={loaded})")
        self.rc.check("sizes", not bad, "; ".join(bad) or f"{len(names)} sizes restored, replies equal", sizes=out)

    def settled(self):
        def ok():
            c = self.c()
            try:
                active = C.rank_values(c, "spill_restores_active")
                pending = C.rank_values(c, "spill_writes_pending")
            except C.TelemetryError:
                return None
            return c if active and pending and max(active.values()) == 0 and max(pending.values()) == 0 else None
        c = C.wait_until(ok, 120, 0.5)
        cc = c or self.c()
        active = C.rank_values(cc, "spill_restores_active")
        pending = C.rank_values(cc, "spill_writes_pending")
        self.rc.check("settled", bool(c) and self.srv.alive(),
                      f"restores_active={active}, writes_pending={pending}",
                      restores_active=active, writes_pending=pending)

    def temporaries(self, check):
        found = {}
        for r, d_ in self.ranks.items():
            try:
                found[r] = sorted(p for p in d_.list() if C.kind_of(p) == "temp")
            except (RuntimeError, OSError, subprocess.SubprocessError) as e:
                return self.rc.add(check, "FAIL", f"could not list rank {r}: {e}")
        if not found:
            return self.rc.add(check, "SKIP", "no rank directory given")
        n = sum(len(v) for v in found.values())
        self.rc.check(check, n == 0, f"temporaries per rank: { {r: len(v) for r, v in found.items()} }", temporaries=found)

    def go(self) -> int:
        a = self.a
        if not self.srv.wait_healthy(a.health_timeout):
            self.rc.add("health", "FAIL", f"{self.srv.url} not healthy: {self.srv.health()}")
            return self.rc.finish(a.receipt)
        c0 = self.c()
        self.rc.doc["counters_before"] = c0
        if 1 not in c0.sources:
            self.rc.add("rank endpoints", "FAIL", "rank 1 endpoint is required (--worker-metrics-url); rank-local "
                        "spill cannot be inferred from head")
            return self.rc.finish(a.receipt)
        try:
            C.require_group(c0, "spill", ranks=(0, 1))
        except C.TelemetryError as e:
            self.rc.add("spill tier", "FAIL", str(e))
            return self.rc.finish(a.receipt)
        getattr(self, "phase_" + a.phase)()
        try:
            self.rc.doc["counters_after"] = self.c()
        except C.TelemetryError as e:
            self.rc.add("final counters", "FAIL", str(e))
        self.rc.doc["files"] = self.files
        return self.rc.finish(a.receipt, a.strict)

    def phase_main(self):
        a = self.a
        checks = a.checks.split(",") if a.checks else MAIN_CHECKS
        names = [CHECK_ITEM[c] for c in checks if c in CHECK_ITEM]
        if "dual-restore" in checks:
            names.append("D2")
        if "sizes" in checks:
            names += [n for n in self.its if n.startswith("Z")]
        for n in names:
            self.seed_item(n)
        ev = self.evict()
        self.rc.doc["eviction"] = ev
        if not ev["complete"]:
            C.log("WARNING: eviction incomplete: disk hits may still be memory hits")
        r_corrupt = a.fault_rank if a.fault_rank is not None else 0
        r_trunc = a.fault_rank if a.fault_rank is not None else (1 if 1 in self.ranks else 0)
        for chk in checks:
            try:
                if chk == "evict":
                    self.disk_hit("E1", "evict", {"eviction": ev})
                elif chk == "corrupt-block":
                    self.fault(chk, "CB", r_corrupt, "session", "corrupt")
                elif chk == "corrupt-small":
                    self.fault(chk, "CS", r_corrupt, "session", "corrupt")
                elif chk == "truncate-block":
                    self.fault(chk, "TB", r_trunc, "session", "truncate")
                elif chk == "truncate-small":
                    self.fault(chk, "TS", r_trunc, "session", "truncate")
                elif chk == "remove-small":
                    self.fault(chk, "RS", 1 if 1 in self.ranks else 0, "session", "remove")
                elif chk == "pictures":
                    self.disk_hit("P1", "pictures", {"eviction": ev})
                elif chk == "cancel":
                    self.cancel()
                elif chk == "dual-restore":
                    self.dual()
                elif chk == "sizes":
                    self.sizes()
                elif chk == "settled":
                    self.settled()
                else:
                    self.rc.add(chk, "FAIL", "unknown check")
            except Exception as e:  # noqa: BLE001
                self.rc.add(chk, "FAIL", f"{type(e).__name__}: {e}")

    def phase_prerestart(self):
        st = load_state(self.a.state)
        names = ("R1", "MM", "P2") if self.a.pictures else ("R1", "MM")
        for n in names:
            self.seed_item(n)
        self.ensure_disk(names)
        st["files"] = {n: {str(r): f for r, f in self.files.get(n, {}).items()} for n in names}
        st.pop("dropped", None)
        save_state(self.a.state, st)
        C.log("prerestart: seeded; stop.sh, then drop, then start.sh, then --phase postrestart")

    def phase_postrestart(self):
        c = self.c()
        recovered = C.rank_values(c, "spill_recovery_total", outcome="recovered")
        self.rc.check("recovered points", all_ranks(recovered, 1),
                      f"spill_recovery_total{{outcome=recovered}} per rank {recovered or 'not reported'}")
        self.disk_hit("R1", "restart")
        if self.a.pictures:
            if "P2" in (load_state(self.a.state).get("files") or {}):
                self.disk_hit("P2", "restart: picture point restores")
            else:
                self.rc.add("restart: picture point restores", "FAIL",
                            f"no P2 in --state {self.a.state}: run prerestart with --pictures too")
        self.missing_rank1()
        self.temporaries("no temporaries after a clean restart")

    def missing_rank1(self):
        st = load_state(self.a.state)
        dr = st.get("dropped") or {}
        if dr.get("item") != "MM" or "error" in dr or "path" not in dr:
            return self.rc.add("missing-rank1", "SKIP", f"rank 1 file was not removed while stopped "
                               f"(--state {self.a.state}: {dr or 'no drop recorded'})")
        c0 = self.c()
        row = self.hit("MM")
        c1 = self.c()
        ok, detail = self.same("MM", "hit", row)
        try:
            d = self.deltas(c0, c1, ["spill_loaded_total", "spill_entries"] + list(FAIL_FIELDS))
        except C.TelemetryError as e:
            return self.rc.add("missing-rank1", "FAIL", f"missing required spill counter: {e}", row=row)
        loaded = d["spill_loaded_total"]
        fail_sum = sum(rank_sum(d[f]) for f in FAIL_FIELDS)
        no_hit = not loaded or all(v == 0 for v in loaded.values())
        entries = C.rank_values(c1, "spill_entries")
        fewer = len(entries) >= 2 and entries.get(1, 0) < entries.get(0, 0)
        why = []
        if not no_hit:
            why.append(f"restored though rank 1 lacked the file (loaded={loaded})")
        if fail_sum < 1 and not fewer:
            why.append(f"no classified failure or entry-count evidence (entries={entries})")
        if not ok:
            why.append(detail)
        self.rc.check("missing-rank1", not why, "; ".join(why) or
                      f"not restored (failures={fail_sum}, entries={entries}), {detail}",
                      dropped=dr, row=row, deltas=d)

    def phase_prekill(self):
        a = self.a
        st = load_state(a.state)
        self.seed_item("K1")
        self.ensure_disk(["K1"])
        if a.resolve_cmd:
            p = subprocess.run(a.resolve_cmd, shell=True, capture_output=True, text=True, timeout=120)
            if not self.rc.check("kill: PIDs resolved", p.returncode == 0,
                                 f"{a.resolve_cmd!r} exit {p.returncode} {(p.stdout + p.stderr).strip()[-200:]}"):
                return
        c0 = self.c()
        box = {}
        th = threading.Thread(target=lambda: box.update(row=self.srv.stream(self.m("K2", Q_SEED), self.mt)))
        th.start()

        def queued():
            c = self.c()
            pending = C.rank_values(c, "spill_writes_pending")
            return c if pending and max(pending.values()) > 0 else None
        hit = C.wait_until(lambda: queued() or (None if th.is_alive() else "done"), a.commit_timeout, 0.01)
        at_kill = hit if isinstance(hit, dict) else self.c()
        pending = C.rank_values(at_kill, "spill_writes_pending")
        kinfo = {"writes_pending_at_kill": pending, "reply_done_before_kill": not th.is_alive()}
        if a.kill_cmd:
            p = subprocess.run(a.kill_cmd, shell=True, capture_output=True, text=True, timeout=120)
            self.rc.check("kill", p.returncode == 0, f"{a.kill_cmd!r} exit {p.returncode} "
                          f"{(p.stdout + p.stderr).strip()[-200:]}; writes_pending at kill {pending}", **kinfo)
        else:
            print("KILL NOW: kill -9 both ranks, then restart and run --phase postkill", flush=True)
        th.join(a.timeout)
        st["prekill"] = kinfo
        save_state(a.state, st)
        self.rc.doc["prekill"] = kinfo

    def phase_postkill(self):
        st = load_state(self.a.state)
        c = self.c()
        recovered = C.rank_values(c, "spill_recovery_total", outcome="recovered")
        self.rc.doc["recovery"] = recovered
        self.disk_hit("K1", "kill: committed point restores")
        c0 = self.c()
        row = self.hit("K2")
        ok, detail = self.same("K2", "hit", row)
        try:
            loaded = C.rank_deltas(c0, self.c(), "spill_loaded_total")
        except C.TelemetryError:
            loaded = {}
        pk = st.get("prekill") or {}
        name = "kill: in-flight point hits or misses safely"
        how = f"{'from disk' if all_ranks(loaded, 1) else 'recomputed'}; {detail}"
        if not ok:
            self.rc.add(name, "FAIL", how, row=row, prekill=pk)
        elif not pk.get("writes_pending_at_kill") or max(pk["writes_pending_at_kill"].values()) == 0:
            self.rc.add(name, "SKIP", f"reply equal ({how}), but no write was pending at the kill ({pk or 'no state'})",
                        row=row, prekill=pk)
        else:
            self.rc.add(name, "PASS", f"killed with pending writes {pk['writes_pending_at_kill']}; {how}",
                        row=row, prekill=pk)
        self.temporaries("no temporaries after recovery")

    def phase_floor(self):
        a = self.a
        est = estimate(int(self.its["F1"]), a.bytes_per_position, a.small_state_bytes)
        self.rc.doc["floor_estimate"] = dict(est, margin_bytes=a.floor_margin_bytes)
        if a.floor_margin_bytes and est["need_bytes"] <= a.floor_margin_bytes:
            self.rc.add("floor: sizing", "FAIL", f"F1 estimate {est['need_bytes']} B is not above margin "
                        f"{a.floor_margin_bytes} B", estimate=est)
        c0 = self.c()
        before = {r: d.list() for r, d in self.ranks.items()}
        row = self.srv.chat(self.m("F1", Q_SEED), self.mt)
        ok, detail = self.same("F1", "seed", row)
        self.evict()
        C.wait_until(lambda: (lambda p: p and max(p.values()) == 0)(C.rank_values(self.c(), "spill_writes_pending")),
                     a.commit_timeout, 0.5)
        time.sleep(0.3)
        c1 = self.c()
        try:
            written = C.rank_deltas(c0, c1, "spill_written_total")
            failed = C.rank_deltas(c0, c1, "spill_write_failed_total")
            stored = C.rank_deltas(c0, c1, "spill_stored_bytes")
        except C.TelemetryError as e:
            return self.rc.add("floor", "FAIL", f"missing required spill counter: {e}", row=row)
        new = {r: [p for p in d_.new_files(before[r]) if C.kind_of(p) == "session"] for r, d_ in self.ranks.items()}
        refused = all_ranks(failed, 1) and all_ranks(written, 0) and all_ranks(stored, 0)
        nothing = not any(new.values())
        self.rc.check("floor", refused and nothing and ok,
                      f"write_failed={failed}, written={written}, stored={stored}, new_files={ {r: len(v) for r, v in new.items()} }, "
                      f"estimated need {est['need_bytes']} B, margin {a.floor_margin_bytes or '?'} B; {detail}",
                      row=row, write_failed=failed, written=written, stored=stored, estimate=est)
        r2 = self.hit("F1")
        ok2, d2 = self.same("F1", "hit", r2)
        self.rc.check("floor: memory still serves", ok2, d2, row=r2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for p in (sub.add_parser("record"), sub.add_parser("run")):
        p.add_argument("--url", default=C.default_url())
        p.add_argument("--model", default=None)
        p.add_argument("--timeout", type=float, default=1800)
        p.add_argument("--label", default="")
    r = sub.choices["record"]
    r.add_argument("--out", required=True)
    r.add_argument("--salt")
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--max-tokens", type=int, default=48)
    r.add_argument("--decoder-tokens", type=int, default=400)
    r.add_argument("--cancel-tokens", type=int, default=500000)
    r.add_argument("--dual-tokens", type=int, default=40000)
    r.add_argument("--kill-tokens", type=int, default=200000)
    r.add_argument("--floor-tokens", type=int, default=200000)
    r.add_argument("--sizes", default="16000,40000,100000")
    u = sub.choices["run"]
    u.add_argument("--baseline", required=True)
    u.add_argument("--phase", required=True, choices=sorted(PHASES))
    u.add_argument("--receipt")
    u.add_argument("--checks")
    u.add_argument("--rank0-dir")
    u.add_argument("--rank1-dir")
    u.add_argument("--rank0-shell", default="")
    u.add_argument("--rank1-shell", default="")
    u.add_argument("--sudo", action="store_true")
    u.add_argument("--fault-rank", type=int, choices=(0, 1))
    u.add_argument("--max-fillers", type=int, default=120)
    u.add_argument("--fillers", type=int, default=24)
    u.add_argument("--filler-tokens", type=int, default=32000)
    u.add_argument("--commit-timeout", type=float, default=300)
    u.add_argument("--health-timeout", type=float, default=900)
    u.add_argument("--cancel-wait", type=float, default=120)
    u.add_argument("--cancel-delay", type=float, default=0)
    u.add_argument("--max-gap", type=float, default=0)
    u.add_argument("--spill-min-tokens", type=int, default=8192)
    u.add_argument("--kill-cmd")
    u.add_argument("--resolve-cmd")
    u.add_argument("--state")
    u.add_argument("--floor-margin-bytes", type=int, default=0)
    u.add_argument("--pictures", action="store_true")
    u.add_argument("--bytes-per-position", type=int, default=BYTES_PER_POSITION)
    u.add_argument("--small-state-bytes", type=int, default=SMALL_STATE_BYTES)
    u.add_argument("--strict", action="store_true")
    e = sub.add_parser("estimate")
    e.add_argument("--baseline", required=True)
    e.add_argument("--item", default="F1")
    e.add_argument("--bytes", action="store_true")
    e.add_argument("--bytes-per-position", type=int, default=BYTES_PER_POSITION)
    e.add_argument("--small-state-bytes", type=int, default=SMALL_STATE_BYTES)
    d = sub.add_parser("drop")
    d.add_argument("--state", required=True)
    d.add_argument("--item", default="MM")
    d.add_argument("--rank1-dir", required=True)
    d.add_argument("--rank1-shell", default="")
    d.add_argument("--sudo", action="store_true")
    a = C.use_api_key_args(C.add_api_key_arg(ap).parse_args())
    if a.mode == "estimate":
        return estimate_cmd(a)
    if a.mode == "drop":
        return drop(a)
    a.model_given = a.model is not None
    a.model = a.model or os.environ.get("MODEL", C.DEFAULT_MODEL)
    if a.mode == "record":
        return record(a)
    return Run(a).go()


if __name__ == "__main__":
    sys.exit(main())
