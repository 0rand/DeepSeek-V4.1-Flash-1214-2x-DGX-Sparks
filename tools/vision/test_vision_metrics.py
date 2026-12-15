"""CPU-only behavioral checks for the sidecar's real metrics listener."""
import concurrent.futures
import http.client
import os
import socket
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vision_metrics import Listener, Metrics


class TelemetryTests(unittest.TestCase):
    def test_histogram_edges_and_failed_work_population(self):
        metrics = Metrics()
        for duration in (0, .001, .0011, 200):
            metrics.observe("vision_encode_seconds", duration)
        body = metrics.render().decode()
        self.assertIn('tensorfold:vision_encode_seconds_bucket{le="0.001"} 2\n', body)
        self.assertIn('tensorfold:vision_encode_seconds_bucket{le="0.005"} 3\n', body)
        self.assertIn('tensorfold:vision_encode_seconds_bucket{le="+Inf"} 4\n', body)
        self.assertIn('tensorfold:vision_encode_seconds_count 4\n', body)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                metrics.observe("vision_encode_seconds", invalid)

    def test_concurrent_operations_conserve_terminals_and_histograms(self):
        metrics = Metrics()

        def produce(kind):
            for i in range(100):
                metrics.begin()
                metrics.observe("vision_encode_seconds", .01)
                metrics.finish(kind, "limits" if i % 2 else "ok")

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(produce, ("image", "video", "image", "video")))
        body = metrics.render().decode()
        self.assertIn("tensorfold:vision_requests_active 0\n", body)
        for kind in ("image", "video"):
            for outcome in ("ok", "limits"):
                self.assertIn(f'tensorfold:vision_encoder_requests_total{{kind="{kind}",outcome="{outcome}"}} 100\n', body)
        self.assertIn("tensorfold:vision_encode_seconds_count 400\n", body)
        with self.assertRaises(RuntimeError):
            metrics.finish("image", "ok")

    def test_private_binding_requires_separate_key(self):
        with self.assertRaises(ValueError):
            Listener(Metrics(), "0.0.0.0", 0)
        with tempfile.TemporaryDirectory() as root:
            key = Path(root) / "key"
            key.write_text("x" * 32)
            key.chmod(0o644)
            with self.assertRaises(ValueError):
                Listener(Metrics(), "0.0.0.0", 0, key)
            key.chmod(0o600)
            key.write_bytes(b"x" * 256 + b"\n" + b"ignored suffix")
            with self.assertRaises(ValueError):
                Listener(Metrics(), "127.0.0.1", 0, key)

    def test_real_http_auth_limits_and_parallel_scrapes(self):
        with tempfile.TemporaryDirectory() as root:
            key = Path(root) / "key"
            key.write_text("test-private-token-1234567890123456\n")
            key.chmod(0o600)
            metrics = Metrics()
            metrics.observe("video_decode_seconds", .5)
            listener = Listener(metrics, port=0, key_file=key).start()
            host, port = listener.address[:2]

            def request(path="/metrics", authorization=None, method="GET"):
                client = http.client.HTTPConnection(host, port, timeout=3)
                try:
                    headers = {"Authorization": authorization} if authorization else {}
                    client.request(method, path, headers=headers)
                    response = client.getresponse()
                    return response.status, response.read()
                finally:
                    client.close()

            auth = "Bearer " + key.read_text().strip()
            try:
                self.assertEqual(request()[0], 401)
                self.assertEqual(request("/health")[0], 401)
                self.assertEqual(request(authorization="Bearer wrong")[0], 401)
                self.assertEqual(request("/unknown", auth)[0], 404)
                self.assertEqual(request(authorization=auth, method="POST")[0], 501)
                with concurrent.futures.ThreadPoolExecutor(4) as pool:
                    replies = list(pool.map(lambda _: request(authorization=auth), range(12)))
                for status, body in replies:
                    self.assertEqual(status, 200)
                    self.assertIn(b"tensorfold:video_decode_seconds_count 1\n", body)
                    self.assertNotIn(key.read_bytes().strip(), body)
                with socket.create_connection((host, port), timeout=3) as sock:
                    sock.sendall(b"GET /metrics HTTP/1.1\r\nX-Fill: " + b"x" * 9000 + b"\r\n\r\n")
                    self.assertTrue(sock.recv(4096).startswith(b"HTTP/1.0 431"))
                self.assertEqual(request("/health", auth)[0], 200)
            finally:
                listener.close()
            with self.assertRaises(OSError):
                socket.create_connection((host, port), timeout=.2)


if __name__ == "__main__":
    unittest.main()
