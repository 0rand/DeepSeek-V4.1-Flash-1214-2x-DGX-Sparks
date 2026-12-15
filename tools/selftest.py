#!/usr/bin/env python3
"""Self-test of canonical TensorFold 1.4.2 telemetry qualification tools.

CPU-only: starts tools/fake_server.py with canonical /metrics, additive
/v1/load telemetry Snapshot and real session-file fixtures.  Every required
missing metric is a FAIL; no retired /health prompt_cache shape is accepted.

    python3 -I tools/selftest.py [--only compile,kinds,metrics,exact,spill,pool] [--keep]
"""
import argparse
import json
import os
import py_compile
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from served_model import default_model  # noqa: E402

PY = sys.executable or "python3"
FAST = ["--prefill-us-per-token", "5", "--decode-ms-per-token", "0.15"]
results = []


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def run(label, args, expect_ok=True, env=None, timeout=300):
    t0 = time.monotonic()
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, **(env or {})),
                       timeout=timeout)
    ok = (p.returncode == 0) == expect_ok
    results.append((label, ok))
    print(f"{'PASS' if ok else 'FAIL'}  {label}: exit {p.returncode} (expected {'0' if expect_ok else 'non-zero'}), "
          f"{time.monotonic() - t0:.1f}s", flush=True)
    if not ok:
        print("      " + "      ".join(p.stdout.splitlines(True)[-20:]), flush=True)
    return p, ok


class Fake:
    def __init__(self, work, name, args=(), worker=False):
        self.work, self.name, self.args = work, name, list(args)
        self.port = free_port()
        self.worker_port = free_port() if worker else 0
        self.url = f"http://127.0.0.1:{self.port}"
        self.started = False

    def start(self):
        self.log = open(os.path.join(self.work, f"fake-{self.name}.log"), "a")
        cmd = [PY, "-I", os.path.join(HERE, "fake_server.py"), "--port", str(self.port)] + self.args
        if self.worker_port:
            cmd += ["--worker-port", str(self.worker_port)]
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        end = time.monotonic() + 20
        while time.monotonic() < end:
            try:
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(self.url + "/health", timeout=1).read()
                if self.worker_port:
                    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                        f"http://127.0.0.1:{self.worker_port}/metrics", timeout=1).read()
                self.started = True
                return self
            except OSError:
                if self.p.poll() is not None:
                    break
                time.sleep(0.05)
        raise RuntimeError(f"fake {self.name} did not start: {open(os.path.join(self.work, f'fake-{self.name}.log')).read()[-500:]}")

    def stop(self):
        if getattr(self, "p", None) and self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        if getattr(self, "log", None):
            self.log.close()

    def restart(self):
        self.stop()
        self.start()


def tool(name):
    return [PY, "-I", os.path.join(HERE, name)]


def t_compile(work):
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            run(f"py_compile {f}", [PY, "-m", "py_compile", os.path.join(HERE, f)])


def t_exact(work):
    base = Fake(work, "exact-base", *FAST)
    cand = Fake(work, "exact-cand", *FAST)
    bad = Fake(work, "exact-conc-wrong", "--mutate", "conc-wrong", *FAST)
    weak = Fake(work, "exact-weak", "--mutate", "no-token-sha", *FAST)
    j = lambda n: os.path.join(work, n)  # noqa: E731
    try:
        old = j("exact_old.py")
        g = subprocess.run(["git", "-C", ROOT, "show", "e65785c:tools/exact.py"], capture_output=True, text=True)
        if g.returncode == 0:
            open(old, "w").write(g.stdout)
            run(work, "exact: old 4-stream tool records", [PY, "-I", old, "record", "--url", base.url, "--out", j("x-old.json")],
                env={"MODEL": default_model()})
            run(work, "exact: 8-stream record --like a 4-stream record", tool("exact.py") + [
                "record", "--url", cand.url, "--out", j("x-new-like-old.json"), "--like", j("x-old.json")])
            run(work, "exact: compare 4-stream vs 8-stream record", tool("exact.py") + [
                "compare", j("x-old.json"), j("x-new-like-old.json")])
        else:
            print("SKIP  exact: no git history for the old exact.py")
        run(work, "exact: record baseline (8 streams)", tool("exact.py") + ["record", "--url", base.url, "--out", j("x-base.json")])
        run(work, "exact: record candidate --like", tool("exact.py") + [
            "record", "--url", cand.url, "--out", j("x-cand.json"), "--like", j("x-base.json")])
        run(work, "exact: compare identical", tool("exact.py") + ["compare", j("x-base.json"), j("x-cand.json")])
        run(work, "exact: 4-stream record still works", tool("exact.py") + [
            "record", "--url", cand.url, "--out", j("x-cand4.json"), "--like", j("x-base.json"), "--streams", "4"])
        run(work, "exact: compare 8-stream baseline vs 4-stream candidate (extra cases are notes)", tool("exact.py") + [
            "compare", j("x-base.json"), j("x-cand4.json")])
        run(work, "exact: fault conc-wrong caught by record (solo != conc_5..8)", tool("exact.py") + [
            "record", "--url", bad.url, "--out", j("x-bad.json"), "--like", j("x-base.json")], expect_ok=False)
        run(work, "exact: fault conc-wrong caught by compare", tool("exact.py") + [
            "compare", j("x-base.json"), j("x-bad.json")], expect_ok=False)
        run(work, "exact: weak record (no token_sha) refused by compare", tool("exact.py") + [
            "record", "--url", weak.url, "--out", j("x-weak.json"), "--like", j("x-base.json")])
        run(work, "exact: compare refuses weak", tool("exact.py") + ["compare", j("x-base.json"), j("x-weak.json")],
            expect_ok=False)
    finally:
        for f in (base, cand, bad, weak):
            f.stop()


def t_kinds(_work):
    sys.path.insert(0, HERE)
    import checklib as C
    cases = {"abc.tfs": "session", "abc.tmp": "temp", "abc.tfs.tmp": "temp", ".lost": "other",
             "notes.txt": "other", C.SPILL_MARKER: "marker"}
    got = {p: C.kind_of(p) for p in cases}
    bad = {p: (got[p], k) for p, k in cases.items() if got[p] != k}
    ok = not bad
    results.append(("checklib: canonical .tfs session, .tmp temporary and root marker classification", ok))
    print(f"{'PASS' if ok else 'FAIL'}  checklib: kind_of canonical file names" + (f": {bad}" if bad else ""), flush=True)


def t_metrics(work):
    sys.path.insert(0, HERE)
    import checklib as C
    d0, d1 = os.path.join(work, "m-r0"), os.path.join(work, "m-r1")
    f = Fake(work, "metrics", ["--spill-dir", d0, "--spill-dir-rank1", d1], worker=True).start()
    try:
        srv = C.Server(f.url, rank_urls={1: f"http://127.0.0.1:{f.worker_port}"})
        c = srv.counters()
        for group, ranks in (("sessions", (0, 1)), ("spill", (0, 1)), ("logical_pool", (0,))):
            try:
                C.require_group(c, group, ranks=ranks)
                ok, detail = True, ""
            except C.TelemetryError as e:
                ok, detail = False, str(e)
            results.append((f"checklib: canonical {group} required samples are present", ok))
            print(f"{'PASS' if ok else 'FAIL'}  checklib: canonical {group} required samples" + (f": {detail}" if detail else ""), flush=True)
        snap = srv.snapshot()
        ok = snap.get("rank") == 0 and len(snap.get("features") or []) == len(C.FEATURES)
        results.append(("checklib: additive /v1/load telemetry Snapshot", ok))
        print(f"{'PASS' if ok else 'FAIL'}  checklib: additive /v1/load telemetry Snapshot", flush=True)
        for flag, expect in (("missing-spill", "spill"), ("missing-pool", "logical_pool")):
            f2 = Fake(work, f"metrics-{flag}", ["--spill-dir", d0, "--spill-dir-rank1", d1, "--mutate", flag], worker=True).start()
            try:
                c2 = C.Server(f2.url, rank_urls={1: f"http://127.0.0.1:{f2.worker_port}"}).counters()
                try:
                    C.require_group(c2, expect, ranks=(0, 1) if expect != "logical_pool" else (0,))
                    ok, detail = False, "missing metric was accepted"
                except C.TelemetryError as e:
                    ok, detail = True, str(e)
            finally:
                f2.stop()
            results.append((f"checklib: missing {expect} producer fails required group", ok))
            print(f"{'PASS' if ok else 'FAIL'}  checklib: missing {expect} fails" + (f": {detail}" if not ok else ""), flush=True)
        f3 = Fake(work, "metrics-rank", ["--spill-dir", d0, "--spill-dir-rank1", d1, "--mutate", "wrong-rank"], worker=True).start()
        try:
            try:
                C.Server(f3.url, rank_urls={1: f"http://127.0.0.1:{f3.worker_port}"}).counters()
                ok, detail = False, "foreign rank identity was accepted"
            except C.TelemetryError as e:
                ok, detail = True, str(e)
        finally:
            f3.stop()
        results.append(("checklib: rank identity mismatch fails counters()", ok))
        print(f"{'PASS' if ok else 'FAIL'}  checklib: rank identity mismatch" + (f": {detail}" if not ok else ""), flush=True)
    finally:
        f.stop()


def t_exact(work):
    j = lambda n: os.path.join(work, n)
    base = Fake(work, "exact-base", FAST).start()
    cand = Fake(work, "exact-cand", FAST).start()
    weak = Fake(work, "exact-weak", ["--mutate", "short-token-sha"] + FAST).start()
    try:
        run("exact: record baseline", tool("exact.py") + ["record", "--url", base.url, "--out", j("x-base.json")])
        run("exact: record candidate --like", tool("exact.py") + [
            "record", "--url", cand.url, "--out", j("x-cand.json"), "--like", j("x-base.json")])
        run("exact: compare identical full hashes", tool("exact.py") + ["compare", j("x-base.json"), j("x-cand.json")])
        run("exact: shortened token_sha256 is refused", tool("exact.py") + [
            "record", "--url", weak.url, "--out", j("x-weak.json")], expect_ok=False)
        run("exact: compare refuses weak record", tool("exact.py") + [
            "compare", j("x-base.json"), j("x-weak.json")], expect_ok=False)
    finally:
        for f in (base, cand, weak):
            f.stop()


def t_spill(work):
    j = lambda n: os.path.join(work, n)
    base = Fake(work, "spill-base", FAST).start()
    d0, d1 = j("spill-r0"), j("spill-r1")
    cand = Fake(work, "spill-cand", ["--spill-dir", d0, "--spill-dir-rank1", d1, "--mem-points", "3",
                                     "--write-ms", "10", "--restore-ms-per-block", "2"] + FAST, worker=True).start()
    rec, state = j("spill-base.json"), j("spill-state.json")
    dirs = ["--rank0-dir", j("spill-r0/0123456789abcdef/rank0"),
            "--rank1-dir", j("spill-r1/0123456789abcdef/rank1"),
            "--worker-metrics-url", f"http://127.0.0.1:{cand.worker_port}"]
    S = tool("spill_check.py")
    try:
        run("spill: record baseline", S + ["record", "--url", base.url, "--out", rec, "--sizes", "4000,8000",
                                            "--cancel-tokens", "6000", "--dual-tokens", "4000",
                                            "--kill-tokens", "4000", "--floor-tokens", "4000"])
        run("spill: canonical main phase (evict, corruption, truncation, removal, cancel, dual, settled)", S + [
            "run", "--url", cand.url, "--baseline", rec, "--phase", "main",
            "--checks", "evict,corrupt-block,truncate-small,remove-small,cancel,dual-restore,settled",
            "--receipt", j("r-spill-main.json")] + dirs + ["--filler-tokens", "4000", "--commit-timeout", "30"])
        run("spill: prerestart state", S + ["run", "--url", cand.url, "--baseline", rec, "--phase", "prerestart",
                                             "--state", state] + dirs + ["--filler-tokens", "4000", "--commit-timeout", "30"])
        cand.stop()
        run("spill: drop rank 1 session file while stopped", S + ["drop", "--state", state, "--rank1-dir",
                                                                   j("spill-r1/0123456789abcdef/rank1")])
        cand.start()
        run("spill: postrestart recovery and missing rank 1", S + [
            "run", "--url", cand.url, "--baseline", rec, "--phase", "postrestart", "--state", state,
            "--receipt", j("r-spill-restart.json"), "--strict"] + dirs + ["--filler-tokens", "4000", "--commit-timeout", "30"])
    finally:
        base.stop()
        cand.stop()
    # A fresh store with a simulated free-space floor: F1's evicted write must be refused.
    free = 10 ** 9
    f0, f1 = j("floor-r0"), j("floor-r1")
    floor = Fake(work, "spill-floor", ["--spill-dir", f0, "--spill-dir-rank1", f1, "--mem-points", "1",
                                        "--disk-free-bytes", str(free), "--spill-min-free-gib", repr((free - 1000) / 2 ** 30),
                                        "--write-ms", "5"] + FAST, worker=True).start()
    try:
        fdirs = ["--rank0-dir", j("floor-r0/0123456789abcdef/rank0"),
                 "--rank1-dir", j("floor-r1/0123456789abcdef/rank1"),
                 "--worker-metrics-url", f"http://127.0.0.1:{floor.worker_port}"]
        run("spill: floor refusal and memory fallback", S + [
            "run", "--url", floor.url, "--baseline", rec, "--phase", "floor",
            "--floor-margin-bytes", "10000"] + fdirs + ["--commit-timeout", "20"])
    finally:
        floor.stop()


def t_pool(work):
    j = lambda n: os.path.join(work, n)
    args = ["--context", "65536", "--pool", "65536", "--mem-points", "8"] + FAST
    base = Fake(work, "pool-base", args).start()
    cand = Fake(work, "pool-cand", args, worker=True).start()
    rec = j("pool-base.json")
    try:
        run("pool: record baseline", tool("kv_shard_check_e2e.py") + [
            "record", "--url", base.url, "--out", rec, "--carry-tokens", "8000", "--filler-tokens", "4000"])
        run("pool: canonical pool, concurrency, resume and idle", tool("kv_shard_check_e2e.py") + [
            "run", "--url", cand.url, "--baseline", rec, "--receipt", j("r-pool.json"),
            "--worker-metrics-url", f"http://127.0.0.1:{cand.worker_port}",
            "--expect-pool", "65536", "--expect-window", "65536", "--fillers", "3", "--strict"])
        missing = Fake(work, "pool-missing", ["--mutate", "missing-pool"] + args).start()
        try:
            run("pool: missing logical pool fails", tool("kv_shard_check_e2e.py") + [
                "run", "--url", missing.url, "--baseline", rec, "--checks", "pool"], expect_ok=False)
        finally:
            missing.stop()
    finally:
        base.stop()
        cand.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="compile,kinds,metrics,exact,spill,pool")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="tf-canonical-selftest-")
    print(f"selftest: work folder {work}", flush=True)
    for name, fn in (("compile", t_compile), ("kinds", t_kinds), ("metrics", t_metrics),
                     ("exact", t_exact), ("spill", t_spill), ("pool", t_pool)):
        if name in a.only.split(","):
            try:
                fn(work)
            except Exception as e:  # noqa: BLE001
                results.append((name, False))
                print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)
    bad = [n for n, ok in results if not ok]
    print(f"\nselftest: {'PASS' if not bad else 'FAIL'} ({len(results)} expectations, {len(bad)} unmet)"
          + (": " + ", ".join(bad) if bad else ""), flush=True)
    if not bad and not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print(f"selftest: logs kept in {work}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
