#!/usr/bin/env python3
"""CPU-only telemetry identity, private-key, launch and cleanup regressions; no real Docker/SSH/GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NAME = "metrics-lifecycle-test"
TOKEN = "metrics-test-secret-do-not-print"

DOCKER = r'''#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
root = pathlib.Path(os.environ['SIM'])
node = os.environ.get('SIM_HOST', 'head')
state = root / (node + '.json')
names = json.loads(state.read_text()) if state.exists() else []
with (root / 'docker.jsonl').open('a') as f:
    f.write(json.dumps({'node': node, 'args': args}) + '\n')
command = args[0]
if command == 'image':
    print('image-ident')
elif command == 'ps':
    print('\n'.join(names))
elif command == 'inspect':
    if args[-1] not in names:
        sys.exit(1)
    if any('State.Running' in a for a in args):
        print('true')
    elif any('ExitCode' in a for a in args):
        print('0')
elif command == 'run':
    name = args[args.index('--name') + 1]
    if node == 'head' and name == os.environ['CONTAINER_NAME'] and os.environ.get('FAIL_HEAD'):
        sys.exit(125)
    names.append(name)
    state.write_text(json.dumps(names))
    print('container-id')
elif command == 'rm':
    names = [name for name in names if name != args[-1]]
    state.write_text(json.dumps(names))
elif command == 'logs':
    print('fixture log')
'''

NODES = r'''
worker_host() { echo worker; }
configured_workers() { echo 1; }
check_workers() { :; }
need_workers() { :; }
nccl_extra_collect() { :; }
worker() { shift; HOME="$WORKER_HOME" SIM_HOST=worker bash -c "$*"; }
detect_links() {
  MASTER_ADDR=127.0.0.1
  NODE_DEV=(fake fake); NODE_HCAS=(fake fake); NODE_GID=(0 0)
  LINK_HEAD_ADDR=(127.0.0.1 127.0.0.1)
}
rank_nccl_env() { :; }
vision_ready() { return 0; }
rank_nccl_args() { NCCL_ARGS=(); }
image_ident() { echo image-ident; }
memguard_start() { :; }
memguard_stop() { :; }
mem_available_gib() { echo 120; }
save_log() { :; }
worker_save_log() { :; }
'''


class MetricsLifecycle(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tf-metrics-lifecycle-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / "tools/vision/nested").mkdir(parents=True)
        (self.repo / "tools/vision/vision_encoder.py").write_text("VERSION = 1\n")
        (self.repo / "tools/vision/nested/bind.py").write_text("BIND = 1\n")
        for path in ("start.sh", "stop.sh", "scripts/config.sh"):
            shutil.copy2(ROOT / path, self.repo / path)
        (self.repo / "scripts/nodes.sh").write_text(NODES)
        (self.repo / "scripts/banner.sh").write_text("banner() { :; }\n")
        (self.repo / "scripts/prepare.sh").write_text("#!/bin/sh\nexit 0\n")
        (self.repo / "scripts/prepare.sh").chmod(0o755)
        self.home = self.base / "home"
        self.worker_home = self.base / "worker"
        self.sim = self.base / "sim"
        self.bin = self.base / "bin"
        for path in (self.home, self.worker_home, self.sim, self.bin):
            path.mkdir()
        binaries = {
            "docker": DOCKER,
            "flock": "#!/bin/sh\nexit 0\n",
            "hostname": "#!/bin/sh\necho 127.0.0.1\n",
            "ss": "#!/bin/sh\ncase \"$*\" in *-H*) exit 0;; *) echo LISTEN;; esac\n",
            "curl": "#!/bin/sh\ncase \"$*\" in *completions*) echo '{\"choices\":[{\"message\":{\"content\":\"OK\"}}],\"usage\":{\"completion_tokens\":1}}';; *) echo '{\"requests_running\":0}';; esac\n",
            "scp": "#!/usr/bin/env bash\nset -eu\n[[ $1 != -q ]] || shift\ntarget=${2#*:}\nmkdir -p \"$WORKER_HOME/$(dirname \"$target\")\"\ncp \"$1\" \"$WORKER_HOME/$target\"\n",
        }
        # The API port check uses ss without -H too; restrict its fake LISTEN to the vision RPC port.
        binaries["ss"] = "#!/bin/sh\ncase \"$*\" in *-H*) exit 0;; *18950*) echo LISTEN;; esac\n"
        for name, body in binaries.items():
            path = self.bin / name
            path.write_text(body)
            path.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.home), WORKER_HOME=str(self.worker_home),
                        PATH=str(self.bin) + os.pathsep + os.environ["PATH"], SIM=str(self.sim),
                        IMAGE="test-image", CONTAINER_NAME=NAME, WORKER="worker", PREPARE="0",
                        MODEL_DIR=str(self.base / "model"), MIN_AVAIL_GIB="0", MEMGUARD_GIB="0",
                        VISION="1", API_KEY="0", TF_METRICS_HOST="127.0.0.1", TF_METRICS_PORT="8101",
                        VISION_METRICS_HOST="127.0.0.1", VISION_METRICS_PORT="18951",
                        STATE_DIR=str(self.home / "state"), CACHE_ROOT=str(self.home / "cache"),
                        METRICS_KEY_FILE=str(self.home / "state/metrics-key"))
        for key in ("TF_METRICS_KEY_FILE", "VISION_METRICS_KEY_FILE", "DRY_RUN", "FAIL_HEAD"):
            self.env.pop(key, None)

    def run_script(self, name, extra=None):
        return subprocess.run(["bash", name], cwd=self.repo, env=dict(self.env, **(extra or {})),
                              capture_output=True, text=True, timeout=15)

    def shell(self, body, extra=None):
        return subprocess.run(["bash", "-c", "set -euo pipefail; source scripts/config.sh; source scripts/nodes.sh; " + body],
                              cwd=self.repo, env=dict(self.env, **(extra or {})), capture_output=True, text=True, timeout=15)

    def key(self, name="metrics-key", token=TOKEN, mode=0o600):
        path = self.home / "state" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token + "\n")
        path.chmod(mode)
        return path

    def calls(self):
        path = self.sim / "docker.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def worker_key(self):
        return self.worker_home / (".local/state/dsv41-tensorfold/metrics-" + NAME) / "key"

    def assert_ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_key_is_shared_but_worker_env_is_rank_one_only(self):
        self.assert_ok(self.run_script("start.sh"))
        key = Path(self.env["METRICS_KEY_FILE"])
        self.assertEqual(key.stat().st_mode & 0o777, 0o600)
        self.assertEqual(key.read_bytes(), self.worker_key().read_bytes())
        runs = [c for c in self.calls() if c["args"][0] == "run"]
        worker = next(c["args"] for c in runs if c["node"] == "worker")
        head = next(c["args"] for c in runs if "TF_TP_RANK=0" in c["args"])
        vision = next(c["args"] for c in runs if "/vision/vision_encoder.py" in c["args"])
        self.assertIn("TF_METRICS_PORT=8101", worker)
        self.assertIn("TF_METRICS_HOST=127.0.0.1", worker)
        self.assertFalse(any(arg.startswith("TF_METRICS_") for arg in head))
        self.assertIn(str(key) + ":/run/secrets/tensorfold-metrics-key:ro", vision)
        self.assertEqual(vision[vision.index("--host") + 1], "127.0.0.1")
        self.assertEqual(vision[vision.index("--port") + 1], "18950")
        self.assertEqual(vision[vision.index("--metrics-port") + 1], "18951")
        self.assertIn("TENSORFOLD_PHASE_METRICS=1", worker)
        self.assertIn("TENSORFOLD_PHASE_METRICS=1", head)
        self.assertNotEqual(key.read_bytes(), (self.home / "state/rank-secret").read_bytes())

    def test_dry_run_prints_file_mappings_not_secrets_and_writes_no_keys(self):
        result = self.run_script("start.sh", {"DRY_RUN": "1"})
        self.assert_ok(result)
        self.assertIn("--metrics-key-file", result.stdout)
        self.assertIn("TF_METRICS_PORT=8101", result.stdout)
        self.assertFalse(Path(self.env["METRICS_KEY_FILE"]).exists())
        self.assertFalse(self.worker_key().exists())
        self.assertFalse(any(c["args"][0] in ("run", "stop", "rm") for c in self.calls()))
        self.key()
        result = self.run_script("start.sh", {"DRY_RUN": "1"})
        self.assert_ok(result)
        self.assertNotIn(TOKEN, result.stdout + result.stderr)

    def test_invalid_key_authentication_configuration_starts_nothing(self):
        for token, mode in (("", 0o600), ("has space", 0o600), (TOKEN, 0o644)):
            with self.subTest(token=token, mode=mode):
                self.key(token=token, mode=mode)
                result = self.run_script("start.sh")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(c["args"][0] == "run" for c in self.calls()))
                self.assertNotIn(TOKEN, result.stdout + result.stderr)

    def test_api_and_tp_credentials_cannot_be_reused(self):
        self.key()
        for name in ("api-key", "rank-secret"):
            with self.subTest(name=name):
                other = self.key(name=name)
                result = self.run_script("start.sh")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("must not reuse", result.stdout + result.stderr)
                self.assertFalse(any(c["args"][0] == "run" for c in self.calls()))
                other.unlink()

    def test_failed_head_launch_cleans_owned_listeners_and_copy_not_source(self):
        self.key()
        result = self.run_script("start.sh", {"FAIL_HEAD": "1"})
        self.assertNotEqual(result.returncode, 0)
        for host in ("head", "worker"):
            path = self.sim / (host + ".json")
            self.assertEqual(json.loads(path.read_text()), [])
        self.assertFalse(self.worker_key().exists())
        self.assertEqual(Path(self.env["METRICS_KEY_FILE"]).read_text(), TOKEN + "\n")

    def test_stop_removes_sidecar_and_orphan_worker_copy_preserving_source(self):
        self.key()
        worker_key = self.worker_key()
        worker_key.parent.mkdir(parents=True)
        worker_key.write_text(TOKEN)
        (self.sim / "head.json").write_text(json.dumps(["dsv41-vision"]))
        result = self.run_script("stop.sh", {"DRY_RUN": "1"})
        self.assert_ok(result)
        self.assertTrue(worker_key.exists())
        self.assert_ok(self.run_script("stop.sh"))
        self.assertFalse(worker_key.exists())
        self.assertEqual(json.loads((self.sim / "head.json").read_text()), [])
        self.assertTrue(Path(self.env["METRICS_KEY_FILE"]).exists())

    def test_identity_binds_python_settings_and_file_identity_without_secret(self):
        self.key()
        before = self.shell("prepared_state")
        self.assert_ok(before)
        self.assertNotIn(TOKEN, before.stdout)
        for key, value in (("TF_METRICS_HOST", "192.0.2.1"), ("TF_METRICS_PORT", "8102"),
                           ("VISION_METRICS_PORT", "18953"), ("TENSORFOLD_PHASE_METRICS", "0")):
            with self.subTest(key=key):
                after = self.shell("prepared_state", {key: value})
                self.assert_ok(after)
                self.assertNotEqual(before.stdout, after.stdout)
        source = self.repo / "tools/vision/nested/bind.py"
        source.write_text("BIND = 2\n")
        changed_code = self.shell("prepared_state")
        self.assert_ok(changed_code)
        self.assertNotEqual(before.stdout, changed_code.stdout)
        rotated = self.key("replacement", token="other-metrics-key")
        rotated.replace(Path(self.env["METRICS_KEY_FILE"]))
        changed_file = self.shell("prepared_state")
        self.assert_ok(changed_file)
        self.assertNotEqual(changed_code.stdout, changed_file.stdout)
        self.assertNotIn("other-metrics-key", changed_file.stdout)

    def test_missing_python_assets_fail_identity_not_partial_marker(self):
        shutil.rmtree(self.repo / "tools/vision")
        result = self.shell("prepared_state")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")

    def test_disabled_listeners_need_no_metric_key_or_mount(self):
        self.assert_ok(self.run_script("start.sh", {"TF_METRICS_PORT": "0", "VISION_METRICS_PORT": "0"}))
        self.assertFalse(Path(self.env["METRICS_KEY_FILE"]).exists())
        for call in self.calls():
            if call["args"][0] == "run":
                self.assertFalse(any("tensorfold-metrics-key" in arg for arg in call["args"]))


if __name__ == "__main__":
    unittest.main()
