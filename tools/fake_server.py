#!/usr/bin/env python3
"""CPU qualification fixture: canonical /v1/load Snapshot and independent rank /metrics.

This is not a model or a native session-format implementation. Session fixtures use
one checksummed .tfs payload per entry and real atomic writes/reads, permitting
consumer fault regressions without reviving retired /health cache contracts.
The worker listener exposes only /metrics and /readyz, with its own bearer key.
"""
import argparse
import collections
import hashlib
import hmac
import json
import os
import re
import select
import socket
import socketserver
import struct
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I does not add the script's folder
import checklib as C
from checklib import (  # noqa: E402
    DEFAULT_MODEL, SPILL_FIELDS, KV_FIELDS, KV_GAUGES, KV_PART_FIELDS)

WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split()


class Gone(Exception):
    pass


class Fake:
    def __init__(self, a):
        self.a = a
        self.lock = threading.RLock()
        self.gate = threading.Lock()
        self.mem = collections.OrderedDict()
        self.disk = [{}, {}]
        self.counts = [collections.Counter(), collections.Counter()]
        self.work = collections.Counter()
        self.active = self.waiting = 0
        self.last_work = 0
        self.phase = "idle"
        self.roots = []
        self.queued = set()
        self.jobs = collections.deque()
        self.condition = threading.Condition(self.lock)
        self.hist = [{"spill_restore_seconds": [], "spill_write_seconds": []} for _ in range(2)]
        self.disk_free_total = int(getattr(a, "disk_free_bytes", 10 ** 12))
        self.floor = int(getattr(a, "spill_min_free_gib", 0.0) * (1 << 30))
        if a.spill_dir:
            self.roots = [os.path.join(d, "0123456789abcdef", f"rank{r}") for r, d in enumerate(
                [a.spill_dir, a.spill_dir_rank1 or a.spill_dir + "-rank1"])]
            for rank, root in enumerate(self.roots):
                os.makedirs(root, exist_ok=True)
                for name in os.listdir(root):
                    path = os.path.join(root, name)
                    if name.endswith(".tmp"):
                        os.remove(path)
                    elif name.endswith(".tfs"):
                        try:
                            meta, _, _ = self.read_file(path)
                            self.disk[rank][meta["key"]] = meta
                            self.counts[rank]["recovery_recovered_total"] += 1
                        except (OSError, ValueError):
                            self.counts[rank]["recovery_invalid_total"] += 1
            threading.Thread(target=self.writer, daemon=True).start()

    def tokens(self, messages):
        result = []
        for message in messages:
            result.append("<" + message.get("role", "user") + ">")
            content = message.get("content") or ""
            if isinstance(content, list):
                content = " ".join(p.get("text", "") if p.get("type", "text") == "text" else
                                   "<image:" + C.sha(json.dumps(p, sort_keys=True)) + ">" for p in content)
            result.extend(content.split())
        return result + ["<assistant>"]

    def boundaries(self, tokens):
        h = hashlib.sha256()
        out = []
        for i, token in enumerate(tokens, 1):
            h.update(token.encode() + b"\0")
            if i % self.a.grid == 0 and i <= len(tokens) - self.a.window:
                out.append((i, h.copy().hexdigest()))
        return out

    def path(self, rank, key):
        return os.path.join(self.roots[rank], key[:32] + ".tfs")

    @staticmethod
    def read_file(path):
        with open(path, "rb") as f:
            data = f.read()
        if len(data) < 8:
            raise ValueError("truncated header")
        length, crc = struct.unpack("<II", data[:8])
        if length > len(data) - 8:
            raise ValueError("truncated metadata")
        meta = json.loads(data[8:8 + length])
        payload = data[8 + length:]
        if zlib.crc32(payload) != crc:
            raise ValueError("crc")
        return meta, payload, len(data)

    def enqueue_write_locked(self, entry):
        if not self.roots or entry["at"] < self.a.spill_min_tokens:
            return
        key = entry["key"]
        if key in self.queued or any(key in d for d in self.disk):
            return
        self.queued.add(key)
        self.jobs.append(entry)
        for rank in range(2):
            self.counts[rank]["writes_pending"] += 1
        self.condition.notify()

    def retain(self, bounds):
        if not bounds:
            return
        at, key = bounds[-1]
        entry = {"key": key, "at": at, "bounds": bounds}
        self.mem[key] = entry
        self.mem.move_to_end(key)
        self.enqueue_write_locked(entry)
        while len(self.mem) > self.a.mem_points:
            _, old = self.mem.popitem(last=False)
            for rank in range(2):
                self.counts[rank]["session_evictions_total"] += 1
            self.enqueue_write_locked(old)

    def writer(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: bool(self.jobs))
                entry = self.jobs.popleft()
            start = time.monotonic()
            time.sleep(self.a.write_ms / 1000)
            payload = (entry["key"].encode() * max(64, entry["at"] // 32))[:max(4096, entry["at"] * 2)]
            meta = json.dumps(entry, separators=(",", ":")).encode()
            data = struct.pack("<II", len(meta), zlib.crc32(payload)) + meta + payload
            for rank in range(2):
                with self.lock:
                    stored = sum(os.path.getsize(self.path(rank, key)) for key in self.disk[rank]
                                 if os.path.exists(self.path(rank, key)))
                    room = self.disk_free_total - self.floor - stored
                if self.disk_free_total and len(data) > max(0, room):
                    with self.lock:
                        self.counts[rank]["write_failed_total"] += 1
                        self.counts[rank]["writes_pending"] -= 1
                        self.hist[rank]["spill_write_seconds"].append(time.monotonic() - start)
                    continue
                try:
                    path = self.path(rank, entry["key"])
                    with open(path + ".tmp", "wb") as f:
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(path + ".tmp", path)
                    with self.lock:
                        self.disk[rank][entry["key"]] = entry
                        self.counts[rank]["written_total"] += 1
                        self.counts[rank]["written_bytes_total"] += len(data)
                        self.queued.discard(entry["key"])
                except OSError:
                    with self.lock:
                        self.counts[rank]["write_failed_total"] += 1
                finally:
                    with self.lock:
                        if self.counts[rank]["writes_pending"] > 0:
                            # a rejected write already returned its pending count
                            pass
                        self.hist[rank]["spill_write_seconds"].append(time.monotonic() - start)
                        self.counts[rank]["writes_pending"] -= 1

    def best_memory(self, bounds):
        return max((at for at, key in bounds if any(key in dict((h, b) for b, h in e["bounds"])
                                                       for e in self.mem.values())), default=0)

    def restore(self, bounds, best, check_gone):
        if not self.roots or self.a.mutate == "no-disk":
            return best, False
        candidate = next(((at, key) for at, key in reversed(bounds) if at > best and key in self.disk[0]), None)
        if not candidate:
            return best, False
        at, key = candidate
        start = time.monotonic()
        with self.lock:
            self.phase = "restore"
            for counts in self.counts:
                counts["restores_active"] += 1
        try:
            for rank in range(2):
                if key not in self.disk[rank]:
                    with self.lock:
                        self.counts[rank]["load_unfit_total"] += 1
                    return best, False
                path = self.path(rank, key)
                try:
                    with open(path, "rb") as f:
                        data = bytearray()
                        while True:
                            block = f.read(4096)
                            if not block:
                                break
                            data.extend(block)
                            with self.lock:
                                self.counts[rank]["loaded_bytes_total"] += len(block)
                            check_gone()
                            time.sleep(self.a.restore_ms_per_block / 1000)
                    if self.a.mutate != "ignore-crc":
                        self.read_file(path)
                except ValueError as e:
                    with self.lock:
                        self.counts[rank]["crc_failed_total" if str(e) == "crc" else "load_failed_total"] += 1
                    return best, False
                except OSError:
                    with self.lock:
                        self.counts[rank]["load_failed_total"] += 1
                    return best, False
            with self.lock:
                for counts in self.counts:
                    counts["loaded_total"] += 1
                    counts["loaded_tokens_total"] += at
                    counts["session_resumes_nvme_total"] += 1
            return at, True
        finally:
            with self.lock:
                for rank in range(2):
                    self.counts[rank]["restores_active"] -= 1
                    self.hist[rank]["spill_restore_seconds"].append(time.monotonic() - start)

    def run(self, messages, max_tokens, check_gone, emit=None):
        tokens = self.tokens(messages)
        if len(tokens) + 1 > self.a.context and self.a.mutate != "admit-over-window":
            raise ValueError("context_length_exceeded: maximum context length " + str(self.a.context))
        with self.lock:
            self.active += 1
            concurrent = self.active
            self.work["requests_started_total"] += 1
        gate = self.a.serial_prefill
        if gate:
            self.gate.acquire()
        outcome = "error"
        try:
            bounds = self.boundaries(tokens)
            with self.lock:
                best = self.best_memory(bounds)
                if best:
                    for counts in self.counts:
                        counts["session_resumes_ram_total"] += 1
            best, restored = self.restore(bounds, best, check_gone)
            with self.lock:
                self.phase = "prefill"
                self.work["prefill_compute"] += len(tokens) - best
                self.work["prefill_cache"] += best
            time.sleep((len(tokens) - best) * self.a.prefill_us_per_token / 1e6)
            check_gone()
            with self.lock:
                self.retain(bounds)
            if gate:
                self.gate.release()
                gate = False
            salt = "wrong" if restored and self.a.mutate == "restore-wrong" or concurrent > 4 and self.a.mutate == "conc-wrong" else ""
            digest = C.sha("\0".join(tokens) + str(max_tokens) + salt)
            ids = [int(digest[(i * 2) % 60:(i * 2) % 60 + 2], 16) % len(WORDS)
                   for i in range(max(1, min(max_tokens, 12 + int(digest[:2], 16) % 20)))]
            output = [WORDS[i] for i in ids]
            secrets = re.findall(r"SPECIAL ENTRY: (\w+) secret value is (\d+)", " ".join(tokens))
            if secrets:
                output = json.dumps(dict(secrets)).split()
                ids = [int(C.sha(s)[:8], 16) for s in output]
            with self.lock:
                self.phase = "decode"
            for word in output:
                check_gone()
                time.sleep(self.a.decode_ms_per_token / 1000)
                if emit:
                    emit(word + " ")
            with self.lock:
                self.work["decode"] += len(ids)
            outcome = "length" if len(ids) >= max_tokens else "stop"
            tf = {"cached_tokens": best, "prefill_seconds": (len(tokens) - best) * self.a.prefill_us_per_token / 1e6}
            if self.a.mutate != "no-token-sha":
                tf["token_sha256"] = hashlib.sha256(b"".join(struct.pack("<I", i) for i in ids)).hexdigest()
                if self.a.mutate == "short-token-sha":
                    tf["token_sha256"] = tf["token_sha256"][:16]
            return {"text": " ".join(output) + " ", "prompt_tokens": len(tokens), "completion_tokens": len(ids),
                    "cached": best, "finish": outcome, "tensorfold": tf}
        except Gone:
            outcome = "cancelled"
            raise
        finally:
            if gate:
                self.gate.release()
            with self.lock:
                self.active -= 1
                self.work["finished_" + outcome] += 1
                self.last_work = time.time_ns()
                self.phase = "idle" if not self.active else "decode"

    def snapshot(self, rank):
        with self.lock:
            now = time.time_ns()
            counts = self.counts[rank]
            features = ["unsupported"] * len(C.FEATURES)
            for feature in ("sessions", "resource"):
                features[C.FEATURES.index(feature)] = "active"
            features[C.FEATURES.index("spill")] = "active" if self.roots else "disabled"
            features[C.FEATURES.index("logical_pool")] = "active" if rank == 0 else "unsupported"
            session = {"ram_entries": len(self.mem), "ram_bounded_bytes": len(self.mem) * 1024,
                       "ram_kv_bytes": sum(e["at"] * 2 for e in self.mem.values()),
                       "resumes_ram_total": counts["session_resumes_ram_total"],
                       "resumes_nvme_total": counts["session_resumes_nvme_total"],
                       "evictions_total": counts["session_evictions_total"], "drops_total": 0, "covered_drops_total": 0}
            spill = None
            if self.roots:
                stored = sum(os.path.getsize(self.path(rank, key)) for key in self.disk[rank]
                             if os.path.exists(self.path(rank, key)))
                spill = {name: counts[name] for name in C.SPILL_FIELDS}
                spill.update(budget_bytes=64 * 2 ** 30, charged_bytes=stored, stored_bytes=stored,
                             entries=len(self.disk[rank]),
                             disk_free_bytes=max(0, self.disk_free_total - self.floor - stored),
                             disk_free_sampled_at_ns=now)
                spill.update({"recovery_" + outcome + "_total": counts["recovery_" + outcome + "_total"]
                              for outcome in ("recovered", "rejected", "invalid")})
            if self.a.mutate == "missing-spill":
                spill = None
            return {"rank": rank, "world": 2, "sampled_at_ns": now, "last_work_ns": self.last_work,
                    "phase": self.phase, "features": features, "sessions": session, "spill": spill,
                    "resource": {"device_held_bytes": 4096, "device_peak_bytes": 8192, "process_rss_bytes": 16384,
                                 "sampled_at_ns": now, "memory_floor_bytes": None, "memory_headroom_bytes": None,
                                 "allocation_failures_total": None, "admission_failures_total": None},
                    "graph": None, "engram": None, "transport": None, "vision": None, "startup": None}

    def load(self):
        s = self.snapshot(0)
        return {"model": self.a.model, "running": self.active, "waiting": self.waiting,
                "pool": {"capacity": self.a.pool, "available": self.a.pool,
                         "reclaimable": 0, "promised": 0}, "telemetry": s}

    def metrics(self, rank):
        s = self.snapshot(rank)
        lines = []
        families = {}
        def family(name, kind):
            if name not in families:
                families[name] = kind
                lines.append("# HELP tensorfold:" + name + " TensorFold " + name + " fixture.")
                lines.append("# TYPE tensorfold:" + name + " " + kind)
            elif families[name] != kind:
                raise RuntimeError(f"fake metric family {name} kind changed {families[name]} -> {kind}")
        def sample(name, value, labels=None):
            lines.append("tensorfold:" + C.metric_key(name, labels) + " " + str(value))
        def put(name, value, labels=None, kind="gauge"):
            family(name, kind)
            sample(name, value, labels)
        def histogram(name, observations, labels):
            family(name, "histogram")
            for bound in (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1,
                          0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0):
                sample(name + "_bucket", sum(x <= bound for x in observations), {**labels, "le": bound})
            sample(name + "_bucket", len(observations), {**labels, "le": "+Inf"})
            sample(name + "_sum", sum(observations), labels)
            sample(name + "_count", len(observations), labels)
        identity = 0 if rank == 1 and self.a.mutate == "wrong-rank" else rank
        put("rank_info", 1, {"rank": identity, "world": 2})
        put("telemetry_snapshot_timestamp_seconds", s["sampled_at_ns"] / 1e9, {"rank": rank})
        put("telemetry_last_work_timestamp_seconds", s["last_work_ns"] / 1e9, {"rank": rank})
        put("telemetry_phase_info", 1, {"rank": rank, "phase": s["phase"]})
        family("telemetry_feature_info", "gauge")
        for feature, state in zip(C.FEATURES, s["features"]):
            sample("telemetry_feature_info", 1, {"rank": rank, "feature": feature, "state": state})
        for field, value in s["sessions"].items():
            name = {"ram_bounded_bytes": "session_bounded_bytes", "ram_kv_bytes": "session_kv_bytes"}.get(field, "session_" + field)
            if field.startswith("resumes_"):
                put("session_resumes_total", value, {"rank": rank, "tier": field.split("_")[1]}, "counter")
            else:
                put(name, value, {"rank": rank}, "counter" if name.endswith("_total") else "gauge")
        if s["spill"] is not None:
            for name in C.SPILL_FIELDS:
                put("spill_" + name, s["spill"][name], {"rank": rank}, "counter" if name.endswith("_total") else "gauge")
            put("spill_disk_free_sample_timestamp_seconds", s["spill"]["disk_free_sampled_at_ns"] / 1e9, {"rank": rank})
            family("spill_recovery_total", "counter")
            for outcome in ("recovered", "rejected", "invalid"):
                sample("spill_recovery_total", s["spill"]["recovery_" + outcome + "_total"], {"rank": rank, "outcome": outcome})
            for name, observations in self.hist[rank].items():
                histogram(name, observations, {"rank": rank})
        for name, value in s["resource"].items():
            if value is not None:
                put("resource_sample_timestamp_seconds" if name == "sampled_at_ns" else name,
                    value / 1e9 if name == "sampled_at_ns" else value, {"rank": rank})
        if rank == 0:
            put("requests_running", self.active)
            put("requests_waiting", self.waiting)
            put("requests_started_total", self.work["requests_started_total"], kind="counter")
            family("requests_finished_total", "counter")
            for outcome in ("stop", "length", "cancelled", "error"):
                sample("requests_finished_total", self.work["finished_" + outcome], {"outcome": outcome})
            family("scheduler_tokens_total", "counter")
            for mode in ("prefill_compute", "prefill_cache", "decode"):
                sample("scheduler_tokens_total", self.work[mode], {"mode": mode})
            if self.a.mutate != "missing-pool":
                for field in C.POOL_FIELDS:
                    put("kv_pool_" + field + "_tokens", self.a.pool if field in ("capacity", "available") else 0, {"pool": "main"})
            put("kv_capacity_mode", 1, {"mode": "paged"})
        return "\n".join(lines) + "\n"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass

    def send(self, code, obj, content_type="application/json"):
        data = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        key = self.server.key
        if key and not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + key):
            self.send(401, {"error": "unauthorized"})
            return False
        return True

    def gone(self):
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            if ready and self.connection.recv(1, socket.MSG_PEEK) == b"":
                raise Gone()
        except (OSError, ValueError):
            raise Gone()

    def do_GET(self):
        if not self.authorized():
            return
        f, rank = self.server.fake, self.server.rank
        if self.path in ("/metrics", "/v1/metrics") and (rank == 0 or self.path == "/metrics"):
            self.send(200, f.metrics(rank), "text/plain; version=0.0.4")
        elif self.path == "/readyz" and rank == 1:
            s = f.snapshot(rank)
            self.send(200, {"ready": True, **{k: s[k] for k in ("rank", "world", "phase", "sampled_at_ns", "last_work_ns")}})
        elif rank != 0:
            self.send(404, {"error": "not found"})
        elif self.path == "/health":
            self.send(200, {"status": "ok"})
        elif self.path in ("/v1/load", "/v1/memory"):
            self.send(200, f.load())
        elif self.path == "/v1/models":
            self.send(200, {"object": "list", "data": [{"id": f.a.model, "object": "model"}]})
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.authorized():
            return
        if self.server.rank != 0:
            return self.send(405, {"error": "read-only"})
        f = self.server.fake
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        except ValueError:
            return self.send(400, {"error": "invalid JSON"})
        if self.path == "/tokenize":
            return self.send(200, {"count": len(f.tokens(body.get("messages", []))), "max_model_len": f.a.context})
        if self.path != "/v1/chat/completions":
            return self.send(404, {"error": "not found"})
        started = False
        def chunk(obj):
            data = b"data: " + json.dumps(obj).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
        def emit(text):
            nonlocal started
            if not started:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                started = True
            try:
                chunk({"choices": [{"delta": {"content": text}, "finish_reason": None}]})
            except OSError:
                raise Gone()
        try:
            row = f.run(body.get("messages", []), int(body.get("max_tokens", 64)), self.gone,
                        emit if body.get("stream") else None)
            usage = {"prompt_tokens": row["prompt_tokens"], "completion_tokens": row["completion_tokens"],
                     "prompt_tokens_details": {"cached_tokens": row["cached"]}}
            if body.get("stream"):
                chunk({"choices": [{"delta": {}, "finish_reason": row["finish"]}], "usage": usage, "tensorfold": row["tensorfold"]})
                data = b"data: [DONE]\n\n"
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(data), data))
                self.wfile.flush()
            else:
                self.send(200, {"choices": [{"message": {"content": row["text"]}, "finish_reason": row["finish"]}],
                                "usage": usage, "tensorfold": row["tensorfold"]})
        except ValueError as e:
            if not started:
                self.send(400, {"error": str(e)})
        except (Gone, OSError):
            self.close_connection = True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18888)
    ap.add_argument("--worker-port", type=int, default=0)
    ap.add_argument("--api-key-file")
    ap.add_argument("--metrics-key-file")
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--context", type=int, default=1048576)
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--grid", type=int, default=2048)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--mem-points", type=int, default=8)
    ap.add_argument("--spill-dir")
    ap.add_argument("--spill-dir-rank1")
    ap.add_argument("--spill-min-tokens", type=int, default=1024)
    ap.add_argument("--write-ms", type=float, default=40)
    ap.add_argument("--restore-ms-per-block", type=float, default=15)
    ap.add_argument("--disk-free-bytes", type=int, default=10 ** 12)
    ap.add_argument("--spill-min-free-gib", type=float, default=0.0)
    ap.add_argument("--serial-prefill", action="store_true")
    ap.add_argument("--prefill-us-per-token", type=float, default=20)
    ap.add_argument("--decode-ms-per-token", type=float, default=2)
    ap.add_argument("--mutate", default="", choices=("", "restore-wrong", "no-disk", "ignore-crc", "conc-wrong",
                    "no-token-sha", "short-token-sha", "admit-over-window", "missing-pool", "missing-spill", "wrong-rank"))
    a = ap.parse_args()
    a.pool = a.pool or a.context
    fake = Fake(a)
    def listener(port, rank, key):
        server = Server((a.host, port), Handler)
        server.fake, server.rank, server.key = fake, rank, key
        return server
    if a.worker_port:
        worker = listener(a.worker_port, 1, C.file_key(a.metrics_key_file, "--metrics-key-file"))
        threading.Thread(target=worker.serve_forever, daemon=True).start()
    server = listener(a.port, 0, C.file_key(a.api_key_file, "--api-key-file"))
    print(f"fake_server: head={a.port} worker={a.worker_port} mutate={a.mutate or 'none'}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
