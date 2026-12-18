"""CPU-only vision telemetry; the HTTP thread never calls the encoder or CUDA."""
import argparse
import hmac
import ipaddress
import math
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BOUNDS = (.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60, 120)
OUTCOMES = ("ok", "limits", "bad_media", "decode", "timeout", "internal")


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._requests = {kind: [0] * len(OUTCOMES) for kind in ("image", "video")}
        self._active = 0
        self._images = self._frames = self._rows = 0
        self._hist = {name: ([0] * (len(BOUNDS) + 1), 0.0)
                      for name in ("vision_encode_seconds", "video_decode_seconds")}
        self._memory = None
        self._loaded = False
        self._started = time.time()
        self._progress = 0.0

    def begin(self):
        with self._lock:
            self._active += 1

    def finish(self, kind, outcome):
        index = OUTCOMES.index(outcome)
        with self._lock:
            if self._active <= 0:
                raise RuntimeError("unbalanced vision operation")
            self._active -= 1
            self._requests[kind][index] += 1
            self._progress = time.time()

    def observe(self, name, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid duration")
        index = next((i for i, bound in enumerate(BOUNDS) if seconds <= bound), len(BOUNDS))
        with self._lock:
            counts, total = self._hist[name]
            counts[index] += 1
            self._hist[name] = counts, total + seconds

    def image(self, rows):
        if rows < 0:
            raise ValueError("negative row count")
        with self._lock:
            self._images += 1
            self._rows += rows

    def frames(self, count):
        if count < 0:
            raise ValueError("negative frame count")
        with self._lock:
            self._frames += count

    def memory(self, allocated, peak, loaded):
        with self._lock:
            self._memory = allocated, peak
            self._loaded = loaded

    def render(self):
        with self._lock:
            requests = {k: tuple(v) for k, v in self._requests.items()}
            active, images, frames, rows = self._active, self._images, self._frames, self._rows
            hist = {k: (tuple(v), total) for k, (v, total) in self._hist.items()}
            memory, loaded, progress = self._memory, self._loaded, self._progress
        lines = []

        def family(name, kind, help_text):
            lines.extend((f"# HELP tensorfold:{name} {help_text}", f"# TYPE tensorfold:{name} {kind}"))

        def gauge(name, value, help_text):
            family(name, "gauge", help_text)
            lines.append(f"tensorfold:{name} {value}")

        family("vision_encoder_requests_total", "counter", "Completed RPC operations, by kind and terminal outcome.")
        for kind, counts in requests.items():
            for outcome, count in zip(OUTCOMES, counts):
                lines.append(f'tensorfold:vision_encoder_requests_total{{kind="{kind}",outcome="{outcome}"}} {count}')
        gauge("vision_requests_active", active, "RPC operations currently processing, not idle RPC connections.")
        gauge("vision_model_loaded", int(loaded), "Encoder weights resident in the sidecar.")
        for name, value, help_text in (
            ("vision_images_total", images, "Successfully encoded images, including successful work before a later rejection."),
            ("video_frames_total", frames, "Successfully decoded video frames, whether or not subsequently encoded."),
            ("vision_rows_total", rows, "Successfully encoded embedding rows."),
        ):
            family(name, "counter", help_text)
            lines.append(f"tensorfold:{name} {value}")
        for name, (counts, total) in hist.items():
            family(name, "histogram", "Operation duration including failed operations; excludes idle socket time.")
            cumulative = 0
            for bound, count in zip((*BOUNDS, "+Inf"), counts):
                cumulative += count
                lines.append(f'tensorfold:{name}_bucket{{le="{bound}"}} {cumulative}')
            lines.extend((f"tensorfold:{name}_count {cumulative}", f"tensorfold:{name}_sum {total}"))
        if memory is not None:
            gauge("vision_allocated_bytes", memory[0], "Last producer-sampled PyTorch allocated device bytes.")
            gauge("vision_allocated_peak_bytes", memory[1], "PyTorch allocated device peak; scrapes never reset it.")
        gauge("telemetry_snapshot_timestamp_seconds", time.time(), "Exporter CPU state snapshot time.")
        gauge("telemetry_last_work_timestamp_seconds", progress, "Last completed RPC; zero before first work, not an idle freshness signal.")
        gauge("process_start_time_seconds", self._started, "Sidecar process telemetry initialization time.")
        family("telemetry_feature_info", "gauge", "Bounded telemetry feature capability.")
        lines.append('tensorfold:telemetry_feature_info{feature="vision",state="active"} 1')
        return ("\n".join(lines) + "\n").encode("ascii")


class _HeaderLimit(Exception):
    pass


class _Headers:
    def __init__(self, stream, remaining):
        self.stream, self.remaining = stream, remaining

    def readline(self, limit=-1):
        data = self.stream.readline(min(limit if limit >= 0 else self.remaining + 1, self.remaining + 1))
        self.remaining -= len(data)
        if self.remaining < 0:
            raise _HeaderLimit
        return data

    def __getattr__(self, name):
        return getattr(self.stream, name)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def setup(self):
        self.request.settimeout(2)
        super().setup()

    def parse_request(self):
        if len(self.raw_requestline) > 4096:
            self.requestline = ""
            self.request_version = "HTTP/1.0"
            self.command = None
            self.send_error(414)
            return False
        self.rfile = _Headers(self.rfile, 8192 - len(self.raw_requestline))
        try:
            return super().parse_request()
        except _HeaderLimit:
            self.send_error(431)
            return False

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.close_connection = True
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Length", "0") != "0":
            self.send_error(400)
            return
        authorization = self.headers.get_all("Authorization", [])
        token = self.server.token
        if token is not None and (len(authorization) != 1 or not hmac.compare_digest(
                authorization[0].encode("utf-8"), b"Bearer " + token)):
            self.send_response(401)
            self.send_header("WWW-Authenticate", "Bearer")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path not in ("/metrics", "/health"):
            self.send_error(404)
            return
        body = self.server.metrics.render() if self.path == "/metrics" else b"metrics exporter ready\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 8
    allow_reuse_address = True

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, *_):
        pass


class Listener:
    def __init__(self, metrics, host="127.0.0.1", port=18952, key_file=None):
        address = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
        token = None
        if key_file:
            with open(key_file, "rb") as stream:
                raw = stream.read(259)
            token = raw.rstrip(b"\r\n")
            if len(raw) > 258 or not token or len(token) > 256 or any(c <= 32 or c >= 127 for c in token):
                raise ValueError("metrics key must contain 1..256 printable non-space ASCII bytes")
            if os.stat(key_file).st_mode & 0o077:
                raise ValueError("metrics key must not be group/world accessible")
        if not address.is_loopback and token is None:
            raise ValueError("non-loopback metrics binding requires --metrics-key-file")
        cls = _Server
        if address.version == 6:
            class IPv6Server(_Server):
                address_family = socket.AF_INET6
            cls = IPv6Server
        self.server = cls((str(address), port), _Handler, bind_and_activate=False)
        self.server.metrics, self.server.token = metrics, token
        self.server.slots = threading.BoundedSemaphore(8)
        try:
            self.server.server_bind()
            self.server.server_activate()
        except BaseException:
            self.server.server_close()
            raise
        self.thread = None

    @property
    def address(self):
        return self.server.server_address

    def start(self):
        if self.thread is not None:
            raise RuntimeError("metrics listener already started")
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
        self.thread.start()
        return self

    def close(self):
        if self.thread is not None:
            self.server.shutdown()
            self.thread.join()
            self.thread = None
        self.server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18952)
    parser.add_argument("--key-file")
    args = parser.parse_args()
    listener = Listener(Metrics(), args.host, args.port, args.key_file).start()
    print("metrics listening on %s:%d" % listener.address[:2], flush=True)
    try:
        listener.thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        listener.close()
