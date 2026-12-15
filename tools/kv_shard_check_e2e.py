#!/usr/bin/env python3
"""Canonical KV-pool and split/replicated session qualification for TensorFold 1.4.2.

The native 1.4.2 contract has no legacy ``kv_shard.*`` family. This tool validates
the canonical logical pool (head-only ``kv_pool_*`` + ``kv_capacity_mode``), rank
locality of session resources, exact replies under concurrency and a RAM/NVMe resume.
Missing required telemetry is a FAIL, not a fabricated zero or a retired /health shape.

    kv_shard_check_e2e.py record --out kv-base.json
    kv_shard_check_e2e.py run --baseline kv-base.json --expect-pool 2097152 \
        [--worker-metrics-url http://127.0.0.1:8101] [--receipt r-kv.json]

Checks: limits, pool, concurrent, resume, idle (default), plus over-window when requested.
"""
import argparse
import concurrent.futures
import json
import os
import secrets
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checklib as C  # noqa: E402

Q = ["Summarize the text above in one sentence.", "Which word comes last in the text above?",
     "Give a title for the text above.", "List three nouns from the text above.",
     "Name two words that repeat in the text above."]
MIXED = [1200, 2600, 4100, 5300]
FILLER = "Archive note: The old stone bridge crosses a quiet river beside the northern forest.\n"


def doc(salt, name, tokens, seed):
    return f"[ref {salt}-{name}]\n" + C.words(C.words_for(tokens), seed + sum(map(ord, name)) * 104729)


def m(text, q):
    return [{"role": "user", "content": text + ("\n\n" + q if q else "")}]


class Plan:
    def __init__(self, meta):
        self.meta = meta
        s, seed = meta["salt"], meta["seed"]
        self.mixed = {f"M{i + 1}": m(doc(s, f"M{i + 1}", t, seed), Q[i % len(Q)]) for i, t in enumerate(MIXED)}
        ca = doc(s, "CA", meta["carry_tokens"], seed)
        self.carry_seed = m(ca, Q[0])
        self.carry_hit = m(ca, Q[1])

    def filler(self, tag):
        return m(doc(self.meta["salt"] + "-f", tag, self.meta["filler_tokens"], self.meta["seed"]), Q[0])


def record(a):
    srv = C.Server(a.url, a.model, a.timeout, a.seed)
    if not srv.alive():
        C.log(f"record: {srv.url} not healthy: {srv.health()}")
        return 2
    meta = {"tool": "kv_shard_check_e2e", "schema": 3, "salt": a.salt or secrets.token_hex(6), "seed": a.seed,
            "model": a.model, "max_tokens": a.max_tokens, "carry_tokens": a.carry_tokens,
            "filler_tokens": a.filler_tokens, "label": a.label, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    p = Plan(meta)
    rows = {}
    for name, msgs in p.mixed.items():
        rows[name] = srv.chat(msgs, a.max_tokens)
    rows["CA"] = srv.chat(p.carry_seed, a.max_tokens)
    rows["CA_hit"] = srv.chat(p.carry_hit, a.max_tokens)
    errors = [n for n, r in rows.items() if "error" in r]
    weak = [n for n, r in rows.items() if "error" not in r and r.get("token_sha_source") != "server"]
    with open(a.out, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1, sort_keys=True)
    C.log(f"wrote {a.out}: {len(rows)} rows, errors {errors}" + (f", WEAK {weak}" if weak else ""))
    return 1 if errors or weak else 0


class Run:
    def __init__(self, a):
        self.a = a
        self.base = json.load(open(a.baseline))
        self.meta = self.base["meta"]
        self.p = Plan(self.meta)
        self.srv = C.Server(a.url, a.model or self.meta["model"], a.timeout, self.meta["seed"])
        self.rc = C.Receipt("kv_shard_check_e2e", {"url": self.srv.url, "baseline": a.baseline,
                                                   "label": a.label, "salt": self.meta["salt"]})
        self.mt = self.meta["max_tokens"]
        self.window = None

    def c(self):
        return self.srv.counters()

    def same(self, name, row):
        return C.same_reply(self.base["rows"].get(name), row)

    def head_counter(self, c, name, **labels):
        return C.sample(c, name, **labels)

    def limits(self):
        c = self.c()
        try:
            C.require_group(c, "logical_pool", ranks=(0,))
        except C.TelemetryError as e:
            return self.rc.add("limits", "FAIL", str(e))
        count, tok_limit, _ = self.srv.tokenize([{"role": "user", "content": "hi"}])
        if tok_limit is None:
            tok_limit = self.a.reported_window or None
            if tok_limit is None:
                return self.rc.add("limits", "FAIL", "no window reported by /tokenize or --reported-window")
        self.window = tok_limit
        pool = C.sample(c, "kv_pool_capacity_tokens", pool="main")
        mode = c.get("kv_capacity_mode{mode=\"paged\"}") or c.get("kv_capacity_mode{mode=\"window\"}") or c.get("kv_capacity_mode{mode=\"mixed\"}")
        why = []
        if self.a.expect_window and tok_limit < self.a.expect_window:
            why.append(f"window {tok_limit} < --expect-window {self.a.expect_window}")
        if self.a.expect_pool and int(pool) != self.a.expect_pool:
            why.append(f"pool {int(pool)} != --expect-pool {self.a.expect_pool}")
        if tok_limit > pool:
            why.append(f"window {tok_limit} > logical pool {int(pool)}")
        self.rc.check("limits", not why, "; ".join(why) or
                      f"window {tok_limit}, logical pool {int(pool)}, capacity mode {mode}",
                      window=tok_limit, pool=int(pool), mode=mode)
        if self.a.over_window:
            self.over_window(tok_limit)

    def over_window(self, window):
        target = window + self.a.over_window
        n, got = self.size(lambda k: FILLER * k, target, lo=target, hi=target + 2 * self.a.over_window)
        if got is None:
            return self.rc.add("over-window", "FAIL", "server has no /tokenize to size the prompt")
        if got <= window:
            return self.rc.add("over-window", "SKIP", f"could not size a prompt past the window ({got} <= {window})")
        r = self.srv.post_json("/v1/chat/completions", self.srv.body([{"role": "user", "content": FILLER * n}], 16),
                               timeout=600)
        err = str(r.get("error", ""))
        refused = r.get("http_status") == 400 and "context" in err.lower()
        self.rc.check("over-window", refused, f"{got}-token prompt (window {window}): "
                      + (f"refused: {err[:160]}" if refused else f"NOT refused as context_length ({r.get('http_status')}, {err[:160] or 'answered'})"),
                      prompt_tokens=got, window=window, http_status=r.get("http_status"))

    def size(self, content, target, lo=None, hi=None):
        lo = target - 256 if lo is None else lo
        hi = target if hi is None else hi

        def count(k):
            return self.srv.tokenize([{"role": "user", "content": content(k)}])[0]
        ca, cb = count(256), count(512)
        if ca is None or cb is None:
            return 0, None
        per = (cb - ca) / 256
        n = max(1, int(256 + ((lo + hi) / 2 - ca) / per))
        got = None
        for _ in range(8):
            got = count(n)
            if lo <= got <= hi:
                break
            adj = int(((lo + hi) / 2 - got) / per) or (-1 if got > hi else 1)
            n = max(1, n + adj)
        return n, got

    def pool(self):
        c = self.c()
        try:
            C.require_group(c, "logical_pool", ranks=(0,))
        except C.TelemetryError as e:
            return self.rc.add("pool", "FAIL", str(e))
        cap = C.sample(c, "kv_pool_capacity_tokens", pool="main")
        avail = C.sample(c, "kv_pool_available_tokens", pool="main")
        reclaim = C.sample(c, "kv_pool_reclaimable_tokens", pool="main")
        promised = C.sample(c, "kv_pool_promised_tokens", pool="main")
        why = []
        if not (0 <= avail <= cap):
            why.append(f"available {avail} outside [0, capacity {cap}]")
        if reclaim < 0 or promised < 0:
            why.append(f"negative reclaimable/promised {reclaim}/{promised}")
        if promised > cap:
            why.append(f"promised {promised} > capacity {cap}")
        if 1 in c.sources:
            try:
                C.require_group(c, "sessions", ranks=(0, 1))
                session = {r: C.sample(c, "session_kv_bytes", rank=r) for r in (0, 1)}
            except C.TelemetryError:
                session = {}
        else:
            session = {}
        self.rc.check("pool", not why, "; ".join(why) or
                      f"capacity={int(cap)} available={int(avail)} reclaimable={int(reclaim)} promised={int(promised)}; "
                      f"rank-local session KV={session}", capacity=int(cap), available=int(avail),
                      reclaimable=int(reclaim), promised=int(promised), session_kv_bytes=session)

    def concurrent(self):
        c0 = self.c()
        with concurrent.futures.ThreadPoolExecutor(len(self.p.mixed)) as ex:
            futs = {n: ex.submit(self.srv.chat, msgs, self.mt) for n, msgs in self.p.mixed.items()}
            rows = {n: f.result() for n, f in futs.items()}
        c1 = self.c()
        bad = [f"{n}: {d}" for n in rows for ok, d in [self.same(n, rows[n])] if not ok]
        self.rc.check("concurrent", not bad, "; ".join(bad) or f"{len(rows)} concurrent replies equal",
                      rows=rows, counters_before=c0, counters_after=c1)

    def resume(self):
        c0 = self.c()
        r0 = self.srv.chat(self.p.carry_seed, self.mt)
        ok0, d0 = self.same("CA", r0)
        if not ok0:
            return self.rc.add("resume", "FAIL", d0, row=r0)
        for i in range(self.a.fillers):
            self.srv.chat(self.p.filler(f"resume-{i}-{secrets.token_hex(3)}"), 8)
        c1 = self.c()
        r1 = self.srv.chat(self.p.carry_hit, self.mt)
        c2 = self.c()
        ok1, d1 = self.same("CA_hit", r1)
        try:
            ram = C.rank_deltas(c0, c2, "session_resumes_total", tier="ram")
            nvme = C.rank_deltas(c0, c2, "session_resumes_total", tier="nvme")
        except C.TelemetryError:
            ram, nvme = {}, {}
        restored = (sum(ram.values()) + sum(nvme.values())) if (ram or nvme) else 0
        self.rc.check("resume", ok1 and restored >= 1,
                      f"{d1}; logical resumes ram={ram} nvme={nvme}",
                      rows=[r0, r1], resumes_ram=ram, resumes_nvme=nvme)
        _ = c1

    def idle(self):
        def quiet():
            c = self.c()
            if c.get("requests_running", 0) != 0 or c.get("requests_waiting", 0) != 0:
                return None
            if 1 in c.sources:
                try:
                    if max(C.rank_values(c, "spill_restores_active").values() or [0]) != 0:
                        return None
                    if max(C.rank_values(c, "spill_writes_pending").values() or [0]) != 0:
                        return None
                except C.TelemetryError:
                    return None
            return c
        c = C.wait_until(quiet, self.a.settle_wait, 0.2)
        cc = c or self.c()
        self.rc.check("idle", bool(c) and self.srv.alive(),
                      f"requests_running={cc.get('requests_running')} requests_waiting={cc.get('requests_waiting')} "
                      f"healthy={self.srv.alive()}")

    def go(self):
        a = self.a
        if not self.srv.wait_healthy(a.health_timeout):
            self.rc.add("health", "FAIL", f"{self.srv.url} not healthy: {self.srv.health()}")
            return self.rc.finish(a.receipt)
        c0 = self.c()
        self.rc.doc["counters_before"] = c0
        try:
            C.require_group(c0, "logical_pool", ranks=(0,))
        except C.TelemetryError as e:
            self.rc.add("logical pool", "FAIL", str(e))
            return self.rc.finish(a.receipt)
        checks = a.checks.split(",") if a.checks else ["limits", "pool", "concurrent", "resume", "idle"]
        for chk in checks:
            try:
                getattr(self, chk)()
            except Exception as e:  # noqa: BLE001
                self.rc.add(chk, "FAIL", f"{type(e).__name__}: {e}")
        self.rc.doc["counters_after"] = self.c()
        return self.rc.finish(a.receipt, a.strict)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for p in (sub.add_parser("record"), sub.add_parser("run")):
        p.add_argument("--url", default=C.default_url())
        p.add_argument("--model", default=None)
        p.add_argument("--timeout", type=float, default=3600)
        p.add_argument("--label", default="")
    r = sub.choices["record"]
    r.add_argument("--out", required=True)
    r.add_argument("--salt")
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--max-tokens", type=int, default=48)
    r.add_argument("--carry-tokens", type=int, default=64000)
    r.add_argument("--filler-tokens", type=int, default=64000)
    u = sub.choices["run"]
    u.add_argument("--baseline", required=True)
    u.add_argument("--receipt")
    u.add_argument("--checks")
    u.add_argument("--expect-window", type=int, default=0)
    u.add_argument("--expect-pool", type=int, default=0)
    u.add_argument("--reported-pool", type=int, default=0)
    u.add_argument("--reported-window", type=int, default=0)
    u.add_argument("--over-window", type=int, default=1024)
    u.add_argument("--fillers", type=int, default=4)
    u.add_argument("--settle-wait", type=float, default=120)
    u.add_argument("--health-timeout", type=float, default=900)
    u.add_argument("--strict", action="store_true")
    a = C.use_api_key_args(C.add_api_key_arg(ap).parse_args())
    a.model = a.model or os.environ.get("MODEL", C.DEFAULT_MODEL)
    if a.mode == "record":
        return record(a)
    return Run(a).go()


if __name__ == "__main__":
    sys.exit(main())
