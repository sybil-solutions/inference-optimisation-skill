import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE_SH = ROOT / "skills" / "inference-optimisation" / "scripts" / "queue.sh"


def _write_fake_bench(path, sleep_s=0.15, fail_name=None, ok_false_name=None):
    path.write_text(
        "import json, os, sys, time\n"
        "cfg = sys.argv[2]\n"
        "name = os.path.splitext(os.path.basename(cfg))[0]\n"
        "ev = os.environ.get('EVENT_LOG')\n"
        "if ev:\n"
        "    with open(ev, 'a') as f:\n"
        "        f.write(f'start {name} {time.monotonic():.4f}\\n')\n"
        f"time.sleep({sleep_s})\n"
        "if ev:\n"
        "    with open(ev, 'a') as f:\n"
        "        f.write(f'end {name} {time.monotonic():.4f}\\n')\n"
        f"if name == {ok_false_name!r}:\n"
        "    print(json.dumps({'name': name, 'ok': False, 'flags': ['REQ_FAIL']}))\n"
        "    sys.exit(0)\n"
        f"if name == {fail_name!r}:\n"
        "    print('boom')\n"
        "    sys.exit(3)\n"
        "print(json.dumps({'name': name, 'ok': True, 'flags': []}))\n"
    )


def _start_health_server():
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"ok"}]}')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1/models"


class QueueTest(unittest.TestCase):
    def _setup_dir(self, td, names, **bench_kwargs):
        d = Path(td)
        (d / "configs").mkdir()
        for n in names:
            (d / "configs" / f"{n}.json").write_text(json.dumps({"name": n}))
        bench = d / "fake_bench.py"
        _write_fake_bench(bench, **bench_kwargs)
        return d, bench

    def test_mkdir_lock_serializes_concurrent_queues(self):
        with tempfile.TemporaryDirectory() as td:
            d, bench = self._setup_dir(td, ["a", "b"], sleep_s=0.25)
            ev = d / "events.log"
            lock = d / "gpu.lock"
            env = dict(
                os.environ,
                BENCH=str(bench),
                EVENT_LOG=str(ev),
                QUEUE_LOCK=str(lock),
                QUEUE_LOCK_MODE="mkdir",
            )
            p1 = subprocess.Popen(["bash", str(QUEUE_SH), "a"], cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            time.sleep(0.05)
            p2 = subprocess.Popen(["bash", str(QUEUE_SH), "b"], cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            _, _ = p1.communicate(timeout=10)
            _, _ = p2.communicate(timeout=10)
            self.assertEqual(p1.returncode, 0)
            self.assertEqual(p2.returncode, 0)
            lines = [l.split() for l in ev.read_text().strip().splitlines()]
            self.assertEqual(len(lines), 4)
            # Second job must not start until first job ended
            self.assertEqual(lines[0][0], "start")
            self.assertEqual(lines[1][0], "end")
            self.assertEqual(lines[2][0], "start")
            self.assertEqual(lines[3][0], "end")
            self.assertGreaterEqual(float(lines[2][2]), float(lines[1][2]))
            self.assertFalse(Path(f"{lock}.d").exists())

    def test_stop_and_restore_order_on_success(self):
        srv, health_url = _start_health_server()
        try:
            with tempfile.TemporaryDirectory() as td:
                d, bench = self._setup_dir(td, ["cand"], sleep_s=0.05)
                ev = d / "events.log"
                env = dict(
                    os.environ,
                    BENCH=str(bench),
                    EVENT_LOG=str(ev),
                    QUEUE_LOCK=str(d / "gpu.lock"),
                    QUEUE_LOCK_MODE="mkdir",
                    QUEUE_STOP_HOST_CMD=f"echo stop_host >> {ev}",
                    QUEUE_RESTORE_HOST_CMD=f"echo restore_host >> {ev}",
                    QUEUE_RESTORE_HEALTH_URL=health_url,
                    QUEUE_RESTORE_TIMEOUT_S="5",
                )
                p = subprocess.run(["bash", str(QUEUE_SH), "cand"], cwd=d, env=env, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                lines = ev.read_text().strip().splitlines()
                self.assertEqual(lines[0], "stop_host")
                self.assertTrue(lines[1].startswith("start cand"))
                self.assertTrue(lines[2].startswith("end cand"))
                self.assertEqual(lines[3], "restore_host")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_restore_runs_and_rc_propagates_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            d, bench = self._setup_dir(td, ["bad"], sleep_s=0.05, fail_name="bad")
            ev = d / "events.log"
            env = dict(
                os.environ,
                BENCH=str(bench),
                EVENT_LOG=str(ev),
                QUEUE_LOCK=str(d / "gpu.lock"),
                QUEUE_LOCK_MODE="mkdir",
                QUEUE_STOP_HOST_CMD=f"echo stop_host >> {ev}",
                QUEUE_RESTORE_HOST_CMD=f"echo restore_host >> {ev}",
            )
            p = subprocess.run(["bash", str(QUEUE_SH), "bad"], cwd=d, env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 3)
            self.assertIn("QUEUE_FAILED", p.stderr)
            lines = ev.read_text().strip().splitlines()
            self.assertEqual(lines[0], "stop_host")
            self.assertEqual(lines[-1], "restore_host")

    def test_ok_false_in_output_fails_queue(self):
        with tempfile.TemporaryDirectory() as td:
            d, bench = self._setup_dir(td, ["softfail"], sleep_s=0.05, ok_false_name="softfail")
            env = dict(
                os.environ,
                BENCH=str(bench),
                QUEUE_LOCK=str(d / "gpu.lock"),
                QUEUE_LOCK_MODE="mkdir",
            )
            p = subprocess.run(["bash", str(QUEUE_SH), "softfail"], cwd=d, env=env, capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("QUEUE_FAILED", p.stderr)

    def test_stale_mkdir_lock_recovered(self):
        with tempfile.TemporaryDirectory() as td:
            d, bench = self._setup_dir(td, ["ok"], sleep_s=0.02)
            lock_dir = d / "gpu.lock.d"
            lock_dir.mkdir()
            (lock_dir / "owner").write_text("pid=999999\nstarted_at=old\n")
            env = dict(
                os.environ,
                BENCH=str(bench),
                QUEUE_LOCK=str(d / "gpu.lock"),
                QUEUE_LOCK_MODE="mkdir",
            )
            p = subprocess.run(["bash", str(QUEUE_SH), "ok"], cwd=d, env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertFalse(lock_dir.exists())


if __name__ == "__main__":
    unittest.main()
