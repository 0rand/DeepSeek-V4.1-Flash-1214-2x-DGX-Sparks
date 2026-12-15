"""Shared qualification client for native telemetry, exact replies and isolated session-file faults.

Health is readiness only. Canonical Prometheus samples retain every label; independent
rank endpoints are authenticated separately and checked against rank_info before merging.
No retired health/cache object is reconstructed. Missing required samples raise
TelemetryError, including disabled/unsupported groups requested by a qualification.
"""
import hashlib
import http.client
import json
import os
import random
import math
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from served_model import default_model

DEFAULT_MODEL = default_model()
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue "
         "side kind head house service friend father power hour game line end member law car city community name "
         "president team minute idea kid body information back parent face others level office door health person "
         "art war history party result change morning reason research girl guy moment air teacher force education "
         "river mountain signal engine garden theory market winter method bridge letter window voice paper field").split()
TOKENS_PER_WORD = 1.15      # this recipe's tokenizer on WORDS prose (exact.py's calibration lands near it)


def log(*m):
    print(*m, file=sys.stderr, flush=True)


def sha(s) -> str:
    return hashlib.sha256(s if isinstance(s, bytes) else s.encode("utf-8")).hexdigest()


def default_url() -> str:
    return os.environ.get("API_URL", "http://127.0.0.1:" + os.environ.get("PORT", "8888"))


_api_key_file = None
_metrics_key_file = None
_rank_urls = {}
_rank_key_files = {}


def add_api_key_arg(ap):
    """Common head API and independent-rank telemetry flags, also accepted after subcommands."""
    def add(parser, child=False):
        default = {"default": __import__("argparse").SUPPRESS} if child else {}
        parser.add_argument("--api-key-file", metavar="PATH", **default,
                            help="head API key file; API_KEY takes precedence (0/1 are switches)")
        parser.add_argument("--metrics-key-file", metavar="PATH", **default,
                            help="metrics-only key fallback for explicitly mapped rank endpoints")
        parser.add_argument("--worker-metrics-url", metavar="URL", **default,
                            help="independent rank-1 metrics endpoint (base URL or /metrics)")
        parser.add_argument("--worker-metrics-key-file", metavar="PATH", **default,
                            help="rank-1 key override; otherwise --metrics-key-file")
        parser.add_argument("--rank-url", action="append", metavar="RANK=URL", **default,
                            help="explicit independent endpoint and expected rank identity; repeatable")
        parser.add_argument("--rank-metrics-key-file", action="append", metavar="RANK=PATH", **default,
                            help="per-rank metrics-only key override; repeatable")
    add(ap)
    for action in ap._actions:
        for parser in getattr(action, "choices", {}).values() if isinstance(getattr(action, "choices", None), dict) else ():
            add(parser, True)
    return ap


def _rank_mapping(items, flag):
    result = {}
    for item in items or []:
        rank, sep, value = item.partition("=")
        if not sep or not rank.isascii() or not rank.isdigit() or not value:
            raise SystemExit(f"{flag}: expected RANK=VALUE")
        r = int(rank)
        if r in result:
            raise SystemExit(f"{flag}: rank {r} mapped more than once")
        result[r] = value
    return result


def use_api_key_args(a):
    global _api_key_file, _metrics_key_file, _rank_urls, _rank_key_files
    _api_key_file = getattr(a, "api_key_file", None)
    _metrics_key_file = getattr(a, "metrics_key_file", None)
    _rank_urls = _rank_mapping(getattr(a, "rank_url", None), "--rank-url")
    _rank_key_files = _rank_mapping(getattr(a, "rank_metrics_key_file", None), "--rank-metrics-key-file")
    worker = getattr(a, "worker_metrics_url", None)
    if worker:
        if 1 in _rank_urls:
            raise SystemExit("rank 1: use --worker-metrics-url or --rank-url, not both")
        _rank_urls[1] = worker
    worker_key = getattr(a, "worker_metrics_key_file", None)
    if worker_key:
        if 1 in _rank_key_files:
            raise SystemExit("rank 1: metrics key specified twice")
        _rank_key_files[1] = worker_key
    if set(_rank_key_files) - set(_rank_urls):
        raise SystemExit("a per-rank metrics key requires an explicit rank endpoint")
    return a


def file_key(path, flag):
    if not path:
        return ""
    try:
        with open(path) as f:
            line = next((x.strip() for x in f if x.strip() and not x.lstrip().startswith("#")), "")
    except OSError as e:
        raise SystemExit(f"{flag}: cannot read it ({e.strerror})")
    if not line:
        raise SystemExit(f"{flag}: key file is empty")
    return line.split(":", 1)[1].strip() if ":" in line else line


def api_key() -> str:
    key = os.environ.get("API_KEY", "").strip()
    return key if key and key not in ("0", "1") else file_key(_api_key_file, "--api-key-file")


def redact(v):
    keys = [(api_key(), "<api-key>")]
    keys += [(file_key(p, "--metrics-key-file"), "<metrics-key>")
             for p in set(_rank_key_files.values()) | {_metrics_key_file} if p]
    if isinstance(v, str):
        for key, replacement in keys:
            if key:
                v = v.replace(key, replacement)
        return v
    if isinstance(v, list):
        return [redact(x) for x in v]
    if isinstance(v, dict):
        return {redact(x): redact(y) for x, y in v.items()}
    return v


def headers(key=None) -> dict:
    h = {"Content-Type": "application/json"}
    key = api_key() if key is None else key
    if key:
        h["Authorization"] = "Bearer " + key
    return h


_units = {}
_units_lock = threading.Lock()


def words(n: int, seed: int) -> str:
    """The first n words of a deterministic prose stream (prefix-stable: words(n) is a prefix of words(n+1))."""
    with _units_lock:
        if seed not in _units:
            _units[seed] = (random.Random(seed), [])
        rng, units = _units[seed]
        while len(units) < n:
            k = rng.randint(6, 16)
            s = [rng.choice(WORDS) for _ in range(k)]
            s[-1] += "."
            units.extend(s)
        return " ".join(units[:n])


def words_for(tokens: int) -> int:
    return max(1, int(tokens / TOKENS_PER_WORD))


SESSION_FIELDS = ("session_ram_entries session_bounded_bytes session_kv_bytes session_evictions_total "
                  "session_drops_total session_covered_drops_total").split()
SPILL_FIELDS = ("budget_bytes charged_bytes stored_bytes entries written_total written_bytes_total loaded_total "
                "loaded_tokens_total loaded_bytes_total restores_active writes_pending write_failed_total "
                "crc_failed_total load_failed_total load_unfit_total disk_free_bytes").split()
POOL_FIELDS = ("capacity", "available", "reclaimable", "promised")
FEATURES = ("sessions", "spill", "logical_pool", "resource", "graph", "engram", "transport", "vision",
            "startup", "memory_floor", "tool_emission", "tool_execution", "compute_execution")
_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+[-+]?\d+)?$")
_LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:[^"\\]|\\[\\n"])*)"\s*(?:,|$)')


class TelemetryError(RuntimeError):
    """A missing, ambiguous, malformed or incorrectly scoped telemetry observation."""


def metric_key(name, labels=None):
    name = name.removeprefix("tensorfold:")
    if not labels:
        return name
    def escaped(value):
        return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
    return name + "{" + ",".join(f'{k}="{escaped(v)}"' for k, v in sorted(labels.items())) + "}"


def split_metric(key):
    name, sep, tail = key.partition("{")
    if not sep:
        return name, {}
    if not tail.endswith("}"):
        raise TelemetryError("invalid metric labels")
    body, labels, at = tail[:-1], {}, 0
    while at < len(body):
        match = _LABEL.match(body, at)
        if not match or match[1] in labels:
            raise TelemetryError(f"invalid or duplicate labels for {name}")
        labels[match[1]] = re.sub(r'\\([\\n"])', lambda m: "\n" if m[1] == "n" else m[1], match[2])
        at = match.end()
        if at == len(body) and body.endswith(","):
            raise TelemetryError(f"trailing label comma for {name}")
    return name.removeprefix("tensorfold:"), labels


def parse_metrics(text: str) -> dict:
    """Parse text exposition strictly, preserving escaped labels and optional timestamps."""
    out = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.fullmatch(line)
        if not match:
            raise TelemetryError(f"malformed Prometheus sample at line {number}")
        name, labels = split_metric(match[1] + (match[2] or ""))
        try:
            value = float(match[3])
        except ValueError as e:
            raise TelemetryError(f"invalid sample value at line {number}") from e
        if not math.isfinite(value):
            raise TelemetryError(f"non-finite sample at line {number}")
        key = metric_key(name, labels)
        if key in out:
            raise TelemetryError(f"duplicate sample {key}")
        out[key] = value
    return out


def sample(c, name, **labels):
    key = metric_key(name, labels)
    if key not in c:
        raise TelemetryError(f"missing required metric {key}")
    return c[key]


def feature_state(c, rank, feature):
    states = [state for state in ("active", "disabled", "unsupported")
              if c.get(metric_key("telemetry_feature_info", {"rank": rank, "feature": feature, "state": state})) == 1]
    if len(states) != 1:
        raise TelemetryError(f"rank {rank}: missing/ambiguous feature {feature}")
    return states[0]


def require_group(c, group, ranks=None):
    ranks = tuple(ranks if ranks is not None else getattr(c, "sources", {0: ""}))
    if not ranks:
        raise TelemetryError("no rank targets configured")
    for rank in ranks:
        state = feature_state(c, rank, group)
        if state != "active":
            raise TelemetryError(f"rank {rank}: requested {group} is {state}")
        names = SESSION_FIELDS if group == "sessions" else ["spill_" + n for n in SPILL_FIELDS] if group == "spill" else []
        for name in names:
            sample(c, name, rank=rank)
        if group == "sessions":
            for tier in ("ram", "nvme"):
                sample(c, "session_resumes_total", rank=rank, tier=tier)
        elif group == "spill":
            sample(c, "spill_disk_free_sample_timestamp_seconds", rank=rank)
            for outcome in ("recovered", "rejected", "invalid"):
                sample(c, "spill_recovery_total", rank=rank, outcome=outcome)
            for histogram in ("spill_restore_seconds", "spill_write_seconds"):
                count = sample(c, histogram + "_count", rank=rank)
                sample(c, histogram + "_sum", rank=rank)
                if sample(c, histogram + "_bucket", rank=rank, le="+Inf") != count:
                    raise TelemetryError(f"rank {rank}: {histogram} +Inf/count mismatch")
        elif group == "logical_pool":
            if rank != 0:
                raise TelemetryError("logical pool belongs to rank 0 only")
            for field in POOL_FIELDS:
                sample(c, "kv_pool_" + field + "_tokens", pool="main")
    return c


class Counters(dict):
    def __init__(self):
        super().__init__()
        self.sources = {}
        self.world = None


def validate_rank(c, expected_rank):
    identities = [(labels, value) for key, value in c.items()
                  for name, labels in [split_metric(key)] if name == "rank_info"]
    if len(identities) != 1:
        raise TelemetryError(f"rank {expected_rank}: expected exactly one rank_info")
    labels, value = identities[0]
    if set(labels) != {"rank", "world"} or labels["rank"] != str(expected_rank) or value != 1:
        raise TelemetryError(f"rank {expected_rank}: endpoint identity mismatch")
    if not labels["world"].isascii() or not labels["world"].isdigit() or int(labels["world"]) <= expected_rank:
        raise TelemetryError(f"rank {expected_rank}: invalid world identity")
    for key in c:
        name, row_labels = split_metric(key)
        if "rank" in row_labels and row_labels["rank"] != str(expected_rank):
            raise TelemetryError(f"rank {expected_rank}: foreign-rank sample {name}")
        if expected_rank != 0 and name.startswith(("kv_pool_", "scheduler_", "requests_", "prefill_")):
            raise TelemetryError(f"rank {expected_rank}: duplicated logical family {name}")
    sample(c, "telemetry_snapshot_timestamp_seconds", rank=expected_rank)
    sample(c, "telemetry_last_work_timestamp_seconds", rank=expected_rank)
    phases = [v for k, v in c.items() for n, lab in [split_metric(k)] if n == "telemetry_phase_info"]
    if phases != [1]:
        raise TelemetryError(f"rank {expected_rank}: missing/ambiguous producer phase")
    return int(labels["world"])


def rank_values(c, name, **labels):
    return {int(lab["rank"]): value for key, value in c.items()
            for n, lab in [split_metric(key)] if n == name and lab.get("rank", "").isdigit()
            and all(lab.get(k) == str(v) for k, v in labels.items())}


def rank_deltas(before, after, name, **labels):
    old, new = rank_values(before, name, **labels), rank_values(after, name, **labels)
    if old.keys() != new.keys() or not new:
        raise TelemetryError(f"{name}: missing or changed rank observations")
    out = {rank: value - old[rank] for rank, value in new.items()}
    if any(value < 0 for value in out.values()):
        raise TelemetryError(f"{name}: counter reset during scenario")
    return out


def kv_pool(c):
    return sample(c, "kv_pool_capacity_tokens", pool="main")


def telemetry_snapshot(document, expected_rank=0):
    """Read the real additive JSON Snapshot, not /health or a synthetic cache object."""
    s = document.get("telemetry") if isinstance(document, dict) else None
    if not isinstance(s, dict) or s.get("rank") != expected_rank:
        raise TelemetryError(f"rank {expected_rank}: missing/mismatched telemetry Snapshot")
    if not isinstance(s.get("world"), int) or s["world"] <= expected_rank:
        raise TelemetryError("invalid Snapshot world")
    if not isinstance(s.get("features"), list) or len(s["features"]) != len(FEATURES):
        raise TelemetryError("missing Snapshot feature states")
    if any(v not in ("active", "disabled", "unsupported") for v in s["features"]):
        raise TelemetryError("invalid Snapshot feature state")
    for field in ("sampled_at_ns", "last_work_ns", "phase"):
        if field not in s:
            raise TelemetryError(f"missing Snapshot {field}")
    return s


class Server:
    def __init__(self, url: str, model: str = DEFAULT_MODEL, timeout: float = 1800, seed: int = 1234,
                 rank_urls=None, rank_key_files=None, metrics_key_file=None):
        url = url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        self.url, self.model, self.timeout, self.seed = url, model, timeout, seed
        self.rank_urls = dict(_rank_urls if rank_urls is None else rank_urls)
        self.rank_key_files = dict(_rank_key_files if rank_key_files is None else rank_key_files)
        self.metrics_key_file = _metrics_key_file if metrics_key_file is None else metrics_key_file
        self.counter_sources = {}

    # ------------------------------------------------------------------ plain requests
    def get(self, path: str, timeout: float = 15, raw: bool = False):
        try:
            with OPENER.open(urllib.request.Request(self.url + path, headers=headers()), timeout=timeout) as r:
                data = r.read()
                return data.decode(errors="replace") if raw else json.loads(data)
        except Exception as e:  # noqa: BLE001 - reported, never a traceback
            return None if raw else {"error": f"{type(e).__name__}: {e}"}

    def post_json(self, path: str, body: dict, timeout: float = None):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), headers())
        t0 = time.monotonic()
        try:
            with OPENER.open(req, timeout=timeout or self.timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}", "http_status": e.code}
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"}
        if isinstance(data, dict):
            data["_seconds"] = time.monotonic() - t0
        return data

    def health(self) -> dict:
        return self.get("/health")

    def alive(self) -> bool:
        h = self.health()
        return isinstance(h, dict) and h.get("status") == "ok"

    def wait_healthy(self, timeout: float = 600) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.alive():
                return True
            time.sleep(2)
        return False

    def load(self):
        return self.get("/v1/load")

    def snapshot(self):
        return telemetry_snapshot(self.load(), 0)

    def counters(self) -> dict:
        """One independently fetched, identity-checked scrape per configured rank."""
        targets = {0: self.url, **self.rank_urls}
        out, seen = Counters(), set()
        for rank, url in sorted(targets.items()):
            url = url.rstrip("/")
            endpoint = url if url.endswith("/metrics") else url + "/metrics"
            parsed = urllib.parse.urlsplit(endpoint)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
                raise TelemetryError(f"rank {rank}: invalid metrics URL (credentials belong in key files)")
            if endpoint in seen:
                raise TelemetryError("rank endpoints must be independent, not the same URL")
            seen.add(endpoint)
            key = file_key(self.rank_key_files.get(rank) or self.metrics_key_file, "--metrics-key-file") \
                if rank in self.rank_urls else api_key()
            try:
                with OPENER.open(urllib.request.Request(endpoint, headers=headers(key)), timeout=15) as response:
                    raw = response.read(8 * 1024 * 1024 + 1)
                if len(raw) > 8 * 1024 * 1024:
                    raise TelemetryError(f"rank {rank}: metrics response exceeds 8 MiB")
                values = parse_metrics(raw.decode("utf-8"))
            except (OSError, ValueError, UnicodeError) as e:
                raise TelemetryError(f"rank {rank}: metrics unavailable ({redact(str(e))})") from e
            world = validate_rank(values, rank)
            if out.world is not None and world != out.world:
                raise TelemetryError("rank endpoints disagree on world identity")
            out.world = world
            overlap = out.keys() & values.keys()
            if overlap:
                raise TelemetryError(f"rank {rank}: duplicate metric across sources: {sorted(overlap)[0]}")
            out.update(values)
            out.sources[rank] = endpoint
        self.counter_sources = dict(out.sources)
        return out

    def tokenize(self, messages: list):
        r = self.post_json("/tokenize", {"model": self.model, "messages": messages,
                                         "chat_template_kwargs": {"enable_thinking": False}}, timeout=600)
        return r.get("count"), r.get("max_model_len"), r

    def body(self, messages: list, max_tokens: int, stream: bool = False) -> dict:
        b = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
             "seed": self.seed, "stream": stream, "chat_template_kwargs": {"enable_thinking": False}}
        if stream:
            b["stream_options"] = {"include_usage": True}
        return b

    def chat(self, messages: list, max_tokens: int = 64) -> dict:
        """One greedy non-streaming request -> a result row (token_sha strong when the server gives it)."""
        r = self.post_json("/v1/chat/completions", self.body(messages, max_tokens))
        return result_row(messages, r)

    # ------------------------------------------------------------------ streaming
    def stream(self, messages: list, max_tokens: int = 64, cancel_after: float = None,
               cancel_on_first: bool = False, cancel: threading.Event = None, first: threading.Event = None,
               keep_text: bool = False) -> dict:
        """A streamed request. cancel_after closes the connection that many seconds after sending, cancel when that
        event is set (the server sees a client that left); first is set at the first content token. Returns a row with
        ttft, the worst inter-token gap, the gap times, and cancelled=True when it was cut before its end."""
        u = urllib.parse.urlsplit(self.url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=self.timeout)
        row = {"prompt_sha": sha(json.dumps(messages, sort_keys=True))}
        cut, done = threading.Event(), threading.Event()
        timer = None

        def close():
            cut.set()
            try:
                if conn.sock:
                    conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        t0 = time.monotonic()
        text, last, gaps, events, usage, tf, finish, ttft = "", None, [], 0, None, {}, None, None
        try:
            conn.request("POST", (u.path.rstrip("/") or "") + "/v1/chat/completions",
                         json.dumps(self.body(messages, max_tokens, stream=True)).encode(), headers())
            if cancel_after is not None:
                timer = threading.Timer(cancel_after, close)
                timer.start()
            if cancel is not None:
                def watch():
                    while not cancel.wait(0.02):
                        if done.is_set():
                            return
                    close()
                threading.Thread(target=watch, daemon=True).start()
            resp = conn.getresponse()
            if resp.status != 200:
                row["error"] = f"HTTP {resp.status}: {resp.read().decode(errors='replace')[:300]}"
                row["http_status"] = resp.status
                return row
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                ev = json.loads(data)
                events += 1
                if ev.get("error"):
                    row["error"] = str(ev["error"])[:300]
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("tensorfold"):
                    tf.update(ev["tensorfold"])
                for ch in ev.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        now = time.monotonic()
                        if ttft is None:
                            ttft = now - t0
                            if first is not None:
                                first.set()
                        elif last is not None:
                            gaps.append(now - last)
                        last = now
                        text += piece
                        if cancel_on_first:
                            close()
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if cut.is_set():
                    break
        except (OSError, http.client.HTTPException, ValueError) as e:
            if not cut.is_set():
                row["error"] = f"{type(e).__name__}: {e}"
        finally:
            done.set()
            if first is not None:
                first.set()          # never leave a waiter hanging on a stream that failed early
            if timer:
                timer.cancel()
            conn.close()
        row["cancelled"] = cut.is_set() and finish is None
        u2 = usage or {}
        tsha, hash_field = token_hash(tf)
        row.update({"prompt_tokens": u2.get("prompt_tokens"), "completion_tokens": u2.get("completion_tokens"),
                    "cached_tokens": (u2.get("prompt_tokens_details") or {}).get("cached_tokens", tf.get("cached_tokens")),
                    "finish_reason": finish, "token_sha": tsha, "token_sha_source": "server" if tsha else None,
                    "token_sha_field": hash_field,
                    "text_sha": sha(text), "text_len": len(text), "events": events,
                    "ttft": round(ttft, 4) if ttft is not None else None,
                    "max_gap": round(max(gaps), 4) if gaps else None, "gaps": len(gaps),
                    "seconds": round(time.monotonic() - t0, 3)})
        if not tsha and not row["cancelled"] and "error" not in row:
            row["error"] = "missing/invalid full server token_sha256"
        if keep_text:
            row["text"] = text
        return row


def token_hash(tf):
    field = "token_sha256" if "token_sha256" in tf else "token_sha"
    value = tf.get(field)
    return (value.lower() if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) else None), field


def result_row(messages, r: dict) -> dict:
    out = {"prompt_sha": sha(json.dumps(messages, sort_keys=True))}
    if "error" in r:
        out["error"] = r["error"]
        if "http_status" in r:
            out["http_status"] = r["http_status"]
        return out
    try:
        ch = r["choices"][0]
        text = ch["message"].get("content") or ""
        u = r.get("usage") or {}
        tf = r.get("tensorfold") or {}
    except (KeyError, IndexError, TypeError) as e:
        out["error"] = f"unexpected reply shape: {e}: {str(r)[:200]}"
        return out
    tsha, hash_field = token_hash(tf)
    out.update({"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "finish_reason": ch.get("finish_reason"), "token_sha": tsha,
                "token_sha_source": "server" if tsha else None, "token_sha_field": hash_field,
                "text_sha": sha(text), "text_len": len(text),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", tf.get("cached_tokens")),
                "prefill_seconds": tf.get("prefill_seconds"), "seconds": round(r.get("_seconds", 0), 3)})
    if not tsha:
        out["error"] = "missing/invalid full server token_sha256"
    return out


def same_reply(base: dict, got: dict):
    """Only equal complete server token-ID SHA256 digests qualify as exact."""
    if base is None:
        return False, "no baseline row"
    for label, row in (("baseline", base), ("request", got)):
        if row.get("error"):
            return False, f"{label} error: {row['error']}"
        value = row.get("token_sha")
        if row.get("token_sha_source") != "server" or not isinstance(value, str) \
                or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
            return False, f"{label}: missing full server token_sha256 (text/truncated hashes cannot qualify)"
    if base.get("prompt_sha") != got.get("prompt_sha"):
        return False, "prompt differs from baseline"
    ok = base["token_sha"].lower() == got["token_sha"].lower()
    return ok, f"token_sha256 {'equal' if ok else 'DIFFERS'}"


def delta(before: dict, after: dict, key: str):
    """after - before for a counter, None when the server does not report it."""
    if key not in before or key not in after:
        raise TelemetryError(f"missing required counter {key}")
    value = after[key] - before[key]
    if value < 0:
        raise TelemetryError(f"counter reset during scenario: {key}")
    return value


def deltas(before: dict, after: dict, keys) -> dict:
    return {k: delta(before, after, k) for k in keys}


def wait_until(pred, timeout: float, interval: float = 1.0):
    end = time.monotonic() + timeout
    while True:
        v = pred()
        if v or time.monotonic() >= end:
            return v
        time.sleep(interval)


class Receipt:
    """Per-check results; PASS / FAIL / SKIP (SKIP = not exercised, with the reason). write() saves the JSON."""

    def __init__(self, tool: str, meta: dict):
        self.doc = {"tool": tool, "meta": dict(meta, time=time.strftime("%Y-%m-%dT%H:%M:%S%z")), "checks": []}

    def add(self, name: str, status: str, detail: str = "", **data):
        assert status in ("PASS", "FAIL", "SKIP")
        self.doc["checks"].append(redact({"check": name, "status": status, "detail": detail, **data}))
        detail = redact(detail)
        print(f"{status:4s} {name}" + (f": {detail}" if detail else ""), flush=True)

    def check(self, name: str, ok: bool, detail: str = "", **data):
        self.add(name, "PASS" if ok else "FAIL", detail, **data)
        return ok

    def failed(self):
        return [c["check"] for c in self.doc["checks"] if c["status"] == "FAIL"]

    def finish(self, path: str = None, strict_skip: bool = False) -> int:
        fails = self.failed()
        skips = [c["check"] for c in self.doc["checks"] if c["status"] == "SKIP"]
        bad = fails + (skips if strict_skip else [])
        self.doc["result"] = "PASS" if not bad else "FAIL"
        self.doc["failed"], self.doc["skipped"] = fails, skips
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w") as f:
                json.dump(redact(self.doc), f, indent=1, sort_keys=True)
        print(f"{self.doc['tool']}: {self.doc['result']} ({len(self.doc['checks'])} checks, {len(fails)} failed"
              f"{', ' + str(len(skips)) + ' skipped' if skips else ''}){(' -> ' + path) if path else ''}", flush=True)
        return 1 if bad else 0


# ---------------------------------------------------------------------- a rank's spill directory
# Operations run as `[shell...] [sudo -n] python3 -c FSOPS <json>`: the same code here and on the worker, and under
# sudo when the engine's containers wrote the files as root. Nothing but these four operations is ever run.
FSOPS = r'''
import json, os, sys
a = json.loads(sys.argv[1])
op, root = a["op"], a["root"]
def files():
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            try:
                st = os.stat(p)
            except OSError:
                continue
            out[os.path.relpath(p, root)] = [st.st_size, st.st_mtime]
    return out
if op == "list":
    r = files()
elif op == "corrupt":
    p = os.path.join(root, a["path"])
    with open(p, "r+b") as f:
        f.seek(0, 2); n = f.tell()
        at = min(max(0, a.get("at", n // 2)), max(0, n - 1))
        f.seek(at); b = f.read(1)
        f.seek(at); f.write(bytes([(b[0] if b else 0) ^ 0xFF]))
        f.flush(); os.fsync(f.fileno())
    r = {"path": a["path"], "size": n, "at": at}
elif op == "truncate":
    p = os.path.join(root, a["path"])
    n = os.path.getsize(p)
    to = a.get("to", n // 2)
    os.truncate(p, to)
    r = {"path": a["path"], "size": n, "to": to}
elif op == "remove":
    p = os.path.join(root, a["path"])
    os.remove(p)
    r = {"path": a["path"]}
elif op == "statvfs":
    s = os.statvfs(root)
    r = {"free": s.f_bavail * s.f_frsize, "total": s.f_blocks * s.f_frsize}
else:
    raise SystemExit("unknown op " + op)
print(json.dumps(r))
'''


class RankDir:
    """One rank's spill root (the host path the engine's --spill-dir maps to), reached here or over a shell prefix."""

    def __init__(self, root: str, shell: str = "", sudo: bool = False, rank: int = 0):
        self.root, self.shell, self.sudo, self.rank = root, shell.split() if shell else [], sudo, rank

    def run(self, op: str, **kw):
        arg = json.dumps(dict(kw, op=op, root=self.root))
        cmd = list(self.shell)
        if self.sudo:
            cmd += ["sudo", "-n"]
        if self.shell:      # a remote shell joins its arguments into one command line: quote them
            import shlex
            cmd += ["python3", "-c", shlex.quote(FSOPS), shlex.quote(arg)]
        else:
            cmd += [sys.executable or "python3", "-c", FSOPS, arg]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(f"rank {self.rank} {op} failed ({p.returncode}): {p.stderr.strip()[-300:]}")
        return json.loads(p.stdout)

    def list(self) -> dict:
        return self.run("list")

    def new_files(self, before: dict) -> dict:
        """Names that did not exist in `before` (a later touch of an older manifest changes only its mtime)."""
        return {k: v for k, v in self.list().items() if k not in before}


# The recipe's own mark at a spill folder's root (scripts/port.sh: start.sh writes it once the folder's checks pass):
# not the store's, and never a temporary.
SPILL_MARKER = ".dsv41-tensorfold-spill"


def kind_of(path: str) -> str:
    """Canonical native sessions are one .tfs file per entry, committed via .tmp + rename."""
    if path == SPILL_MARKER:
        return "marker"
    if path.endswith(".tmp"):
        return "temp"
    return "session" if path.endswith(".tfs") else "other"
