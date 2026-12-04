import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/inference-optimisation/scripts"
sys.path.insert(0, str(SCRIPTS))
import bench


class BenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.previous = os.getcwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.previous)
        self.env = patch.dict(os.environ, {"BENCH_API_KEY": "test-private-token-123"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.key = os.environ["BENCH_API_KEY"]
        self.cfg = {"name": "test", "model": "test-model", "concurrency": 2, "prefill_lengths": [32]}

    def write_config(self):
        Path("config.json").write_text(json.dumps(self.cfg))
        return "config.json"

    def test_real_http_health_chat_and_full_run_use_bearer(self):
        seen = []
        key = self.key

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                seen.append(self.headers.get("Authorization"))
                self.send_response(200 if seen[-1] == "Bearer " + key else 401)
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "test-model"}]}')

            def do_POST(self):
                seen.append(self.headers.get("Authorization"))
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200 if seen[-1] == "Bearer " + key else 401)
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                                 b'data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":3}}\n\n'
                                 b'data: [DONE]\n\n')

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            self.cfg["base_url"] = "http://127.0.0.1:" + str(server.server_port)
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output), patch.object(bench, "on_ac", return_value=True):
                result = bench.run(self.write_config(), reps=2)
            self.assertTrue(result["ok"], result)
            self.assertIn("c2_aggregate", result)
            self.assertGreaterEqual(len(seen), 7)
            self.assertTrue(all(value == "Bearer " + self.key for value in seen))
            self.assertNotIn(self.key, output.getvalue() + Path("ledger.jsonl").read_text())
        finally:
            server.shutdown()
            worker.join()
            server.server_close()

    def test_real_native_process_cli_lifecycle_and_credential_echo(self):
        fixture = Path(__file__).with_name("fake_server.py").read_text()
        executable = Path(self.temp.name) / "llama-server"
        executable.write_text("#!" + sys.executable + "\n" + fixture)
        executable.chmod(0o700)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        self.cfg.update(base_url=f"http://127.0.0.1:{port}",
                        launch=["llama-server", str(port)], health_timeout_s=5)
        env = dict(os.environ, PATH=self.temp.name + os.pathsep + os.environ.get("PATH", ""))
        try:
            result = subprocess.run([sys.executable, str(SCRIPTS / "bench.py"), "run", self.write_config(), "--reps", "1"],
                                    env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            ledger = Path("ledger.jsonl").read_text()
            self.assertTrue(json.loads(ledger)["ok"])
            self.assertIn("startup_s", json.loads(ledger))
            self.assertNotIn(self.key, result.stdout + result.stderr + ledger)
            pid = int(Path("server.pid").read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            # Clean up the fixture if a regression prevents the harness from doing so.
            if Path("server.pid").exists():
                try:
                    os.kill(int(Path("server.pid").read_text()), 15)
                except ProcessLookupError:
                    pass

    def test_no_header_without_key(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertNotIn("Authorization", bench.Server(self.cfg).headers())

    def test_exception_logs_and_ledger_do_not_leak_key(self):
        output = io.StringIO()
        with patch.object(bench.Server, "healthy", return_value=True), \
                patch.object(bench.Server, "chat", side_effect=RuntimeError("echo " + self.key)), \
                patch.object(bench, "on_ac", return_value=True), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = bench.run(self.write_config())
            bench.log("echo", self.key)
            bench.finish({"name": self.key}, [], None)
            bench.show()
        self.assertFalse(result["ok"])
        self.assertIn("REQ_FAIL", result["flags"])
        self.assertNotIn(self.key, output.getvalue() + Path("ledger.jsonl").read_text())

    def test_cli_rejects_credentials_without_command_echo(self):
        self.cfg["launch"] = ["llama-server", "--api-key", self.key]
        result = subprocess.run([sys.executable, str(SCRIPTS / "bench.py"), "run", self.write_config()],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(self.key, result.stdout + result.stderr)
        self.assertNotIn("--api-key", result.stdout + result.stderr)

    def test_all_commands_validated_before_side_effects(self):
        for field in ("launch", "stop", "probe"):
            with self.subTest(field=field):
                self.cfg = {"name": "test", "model": "test", "launch": ["llama-server"]}
                if field == "probe":
                    self.cfg["memory"] = {"probe": ["sh", "-c", "bad"]}
                else:
                    self.cfg[field] = ["sh", "-c", "bad"]
                with patch.object(bench.subprocess, "Popen") as popen, patch.object(bench.Server, "healthy") as health:
                    with self.assertRaises(ValueError):
                        bench.run(self.write_config())
                    popen.assert_not_called()
                    health.assert_not_called()

    def test_native_launch_is_nonblocking_silent_and_stopped(self):
        self.cfg["launch"] = ["llama-server", "--model", "/models/test.gguf"]
        process = Mock()
        process.poll.return_value = None
        with patch.object(bench.subprocess, "Popen", return_value=process) as popen, \
                patch.object(bench, "measure", side_effect=lambda cfg, watch, stop, launch, *args: launch()):
            bench.run(self.write_config())
        self.assertFalse(popen.call_args.kwargs["shell"])
        self.assertEqual(popen.call_args.kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(popen.call_args.kwargs["stderr"], subprocess.DEVNULL)
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=60)

    def test_native_launch_is_stopped_on_measurement_failure(self):
        self.cfg["launch"] = ["mlx_lm.server", "--model", "/models/test"]
        process = Mock()
        process.poll.return_value = None
        def fail(cfg, watch, stop, launch, *args):
            launch()
            raise RuntimeError("failed measurement")
        with patch.object(bench.subprocess, "Popen", return_value=process), patch.object(bench, "measure", side_effect=fail):
            with self.assertRaises(RuntimeError):
                bench.run(self.write_config())
        process.terminate.assert_called_once()

    def test_stop_command_is_captured_without_shell(self):
        self.cfg["stop"] = ["kill", "-TERM", "12345"]
        with patch.object(bench.subprocess, "run") as run, \
                patch.object(bench, "measure", side_effect=lambda cfg, watch, stop, *args: stop()):
            bench.run(self.write_config())
        self.assertEqual(run.call_args.args[0], self.cfg["stop"])
        self.assertTrue(run.call_args.kwargs["capture_output"])
        self.assertFalse(run.call_args.kwargs["shell"])


class CommandTests(unittest.TestCase):
    def test_accepted_commands(self):
        for purpose, argv in (("launch", ["llama-server", "--model", "/models/model with spaces.gguf"]),
                              ("launch", ["mlx_lm.server", "--model", "/models/mlx"]),
                              ("stop", ["kill", "-TERM", "12345"])):
            self.assertEqual(bench.command(argv, purpose), argv)
        self.assertEqual(bench.command(["python3", "mem_macos.py"], "probe"),
                         [sys.executable, str(SCRIPTS / "mem_macos.py")])

    def test_rejected_commands(self):
        bad = [None, "llama-server", [], {}, [12], [""], ["sh", "-c", "true"],
               ["/usr/local/bin/llama-server"], ["./llama-server"], ["evil/llama-server"],
               ["env", "llama-server"], ["sudo", "llama-server"], ["python3", "-c", "print(1)"],
               ["llama-server;id"], ["llama-server", "x;id"], ["llama-server", "$(id)"],
               ["llama-server", "`id`"], ["llama-server", "x|id"], ["llama-server", "x&&id"],
               ["llama-server", ">out"], ["llama-server", "x\nid"], ["llama-server", "x\x00"],
               ["llama-server", ["--model"]]]
        for argv in bad:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                bench.command(argv, "launch")
        for argv in (["python3", "other.py"], ["python3", "mem_macos.py", "extra"],
                     ["python3", "-m", "os"], ["bash", "mem.sh"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                bench.command(argv, "probe")
        for argv in (["kill", "-9", "12345"], ["kill", "-TERM", "-1"], ["kill", "-TERM", "0"],
                     ["kill", "-TERM", "1"], ["kill", "-TERM", "123", "456"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                bench.command(argv, "stop")


class MemoryWatchTests(unittest.TestCase):
    def test_cap_stops_server(self):
        watch = bench.MemWatch({"probe": ["python3", "mem_macos.py"], "cap_gib": 1, "interval_s": 0}, Mock())
        watch.on_trip.side_effect = watch.stop.set
        with patch.object(bench.subprocess, "run", return_value=Mock(stdout=str(2**31))) as run, contextlib.redirect_stdout(io.StringIO()):
            watch.run()
        self.assertTrue(watch.tripped)
        self.assertEqual(watch.peak, 2**31)
        self.assertFalse(run.call_args.kwargs["shell"])
        watch.on_trip.assert_called_once()

    def test_failed_probe_stops_instead_of_silently_disabling_cap(self):
        watch = bench.MemWatch({"probe": ["python3", "mem_macos.py"], "interval_s": 0}, Mock())
        with patch.object(bench.subprocess, "run", side_effect=OSError("probe missing")), contextlib.redirect_stdout(io.StringIO()):
            watch.run()
        self.assertTrue(watch.failed)
        watch.on_trip.assert_called_once()
