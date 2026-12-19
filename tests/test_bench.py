import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "skills" / "inference-optimisation" / "scripts" / "bench.py"
spec = importlib.util.spec_from_file_location("bench", BENCH_PATH)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def make_mock_server(
    *,
    tokens_per_word=1.0,
    cached_tokens_cold=0,
    serialize_cn=False,
    stall_prefill_ms=0,
    loop_text=False,
    logprob_shift=0.0,
    require_auth=None,
):
    state = {"lock": threading.Lock(), "metrics_calls": 0, "prefill_seen": 0, "stall_event": threading.Event()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _check_auth(self):
            if require_auth and self.headers.get("Authorization") != f"Bearer {require_auth}":
                self.send_response(401)
                self.end_headers()
                return False
            return True

        def do_GET(self):
            if not self._check_auth():
                return
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/metrics":
                state["metrics_calls"] += 1
                acc = 10 * state["metrics_calls"]
                drf = 20 * state["metrics_calls"]
                body = (
                    f"spec_decode_num_accepted_tokens_total {acc}\n"
                    f"spec_decode_num_draft_tokens_total {drf}\n"
                    f"gpu_cache_usage_perc 0.25\n"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode())
            prompt = req["messages"][0]["content"]
            words = prompt.split()
            prompt_tokens = 12 + int(round(len(words) * tokens_per_word))
            max_tokens = req.get("max_tokens", 16)

            if not req.get("stream", False):
                shift = logprob_shift
                content = []
                for i in range(min(4, max_tokens)):
                    if shift == 0.0:
                        top = [{"token": "a", "logprob": -0.1}, {"token": "b", "logprob": -2.3}]
                    else:
                        top = [{"token": "b", "logprob": -0.1}, {"token": "a", "logprob": -3.5}]
                    content.append({"token": top[0]["token"], "logprob": top[0]["logprob"], "top_logprobs": top})
                body = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": "ab"}, "logprobs": {"content": content}}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(content)},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            is_prefill = max_tokens == 1
            if is_prefill and stall_prefill_ms > 0 and len(words) > 200:
                state["stall_event"].set()
                time.sleep(stall_prefill_ms / 1000.0)
                state["stall_event"].clear()

            if serialize_cn and max_tokens >= 64:
                ctx = state["lock"]
            else:
                ctx = None

            if ctx:
                ctx.acquire()
            try:
                chunks = 1 if is_prefill else 6
                comp_tokens = 1 if is_prefill else 12
                for i in range(chunks):
                    if stall_prefill_ms > 0 and not is_prefill and i == 2:
                        time.sleep((stall_prefill_ms + 30) / 1000.0)
                    elif not is_prefill:
                        time.sleep(0.015 if serialize_cn else 0.005)
                    piece = ("!" * 80) if (loop_text and not is_prefill) else f"tok{i} "
                    ev = {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                cached = 0
                if is_prefill and "[doc " in prompt:
                    state["prefill_seen"] += 1
                    cached = cached_tokens_cold if state["prefill_seen"] == 1 else prompt_tokens
                end_ev = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    },
                }
                self.wfile.write(f"data: {json.dumps(end_ev)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            finally:
                if ctx:
                    ctx.release()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class BenchTest(unittest.TestCase):
    def setUp(self):
        self._orig_on_ac = bench.on_ac
        bench.on_ac = lambda: True

    def tearDown(self):
        bench.on_ac = self._orig_on_ac

    def _run_in_tmp(self, cfg, **kwargs):
        with tempfile.TemporaryDirectory() as td:
            old = os.getcwd()
            os.chdir(td)
            try:
                cfg_path = Path(td) / "cfg.json"
                cfg_path.write_text(json.dumps(cfg))
                res = bench.run(str(cfg_path), **kwargs)
                ledger = (Path(td) / "ledger.jsonl").read_text().strip().splitlines()
                return res, [json.loads(l) for l in ledger]
            finally:
                os.chdir(old)

    def test_looping_prose_false(self):
        prose = " ".join(f"word{i}" for i in range(200))
        self.assertFalse(bench.looping(prose))

    def test_looping_shingles_true(self):
        rep = " ".join(["the quick brown fox jumps over the lazy dog"] * 20)
        self.assertTrue(bench.looping(rep))

    def test_looping_no_space_garbage(self):
        self.assertTrue(bench.looping("!" * 400))

    def test_looping_cjk_repetition(self):
        self.assertTrue(bench.looping("あいうえお" * 120))

    def test_document_calibration(self):
        for true_tpw in (1.0, 2.5):
            srv, url = make_mock_server(tokens_per_word=true_tpw)
            try:
                s = bench.Server({"base_url": url, "model": "mock"})
                measured = s.calibrate_tokens_per_word()
                self.assertAlmostEqual(measured, true_tpw, delta=0.15)
                doc, _ = bench.document(1000, seed=1, tokens_per_word=measured)
                r = s.chat(doc, 1, temperature=0.0)
                self.assertGreaterEqual(r["prompt_tokens"], 850)
                self.assertLessEqual(r["prompt_tokens"], 1150)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_normal_run_metrics_and_itl(self):
        srv, url = make_mock_server(require_auth="secret-tok")
        os.environ["MOCK_KEY"] = "secret-tok"
        try:
            cfg = {
                "name": "ok-run",
                "base_url": url,
                "model": "mock",
                "api_key_env": "MOCK_KEY",
                "metrics_url": url + "/metrics",
                "concurrency": 4,
                "prefill_lengths": [256],
            }
            res, ledger = self._run_in_tmp(cfg, reps=2, check_prefix_cache=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["flags"], [])
            self.assertIsNotNone(res["c1_decode"])
            self.assertIsNotNone(res["c1_itl_p50_ms"])
            self.assertIsNotNone(res["c1_itl_max_ms"])
            self.assertIsNotNone(res["c4_aggregate"])
            self.assertGreaterEqual(res["c4_effective_concurrency"], 2.6)
            self.assertEqual(res["metrics"]["spec_accept_rate"], 0.5)
            self.assertEqual(len(ledger), 1)
            self.assertGreater(res["prefix_cache_warm_cached_tokens"], 0)
        finally:
            os.environ.pop("MOCK_KEY", None)
            srv.shutdown()
            srv.server_close()

    def test_prefix_cache_hit_flagged(self):
        srv, url = make_mock_server(cached_tokens_cold=64)
        try:
            cfg = {"name": "cache-hit", "base_url": url, "model": "mock", "concurrency": 2, "prefill_lengths": [256]}
            res, _ = self._run_in_tmp(cfg, reps=2, skip_cn=True)
            self.assertIn("PREFIX_CACHE_HIT", res["flags"])
            self.assertEqual(res["prefill_256_cached_tokens"], 64)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_serialized_cn_flagged(self):
        srv, url = make_mock_server(serialize_cn=True)
        try:
            cfg = {"name": "ser", "base_url": url, "model": "mock", "concurrency": 4, "prefill_lengths": []}
            res, _ = self._run_in_tmp(cfg, reps=1)
            self.assertIn("SERIALIZED_CN", res["flags"])
            self.assertLess(res["c4_effective_concurrency"], 2.6)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_mixed_stall_captured(self):
        srv, url = make_mock_server(stall_prefill_ms=80)
        try:
            cfg = {"name": "mixed", "base_url": url, "model": "mock", "concurrency": 1, "prefill_lengths": []}
            res, _ = self._run_in_tmp(cfg, reps=1, mixed_ctx=400)
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(res["mixed"]["itl_max_ms"], 80.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_launch_fail_and_liveness_exit(self):
        cfg_fail = {
            "name": "bad-launch",
            "base_url": "http://127.0.0.1:1",
            "model": "mock",
            "launch": [sys.executable, "-c", "import sys; sys.stderr.write('boom-err'); sys.exit(7)"],
        }
        res, ledger = self._run_in_tmp(cfg_fail, reps=1)
        self.assertFalse(res["ok"])
        self.assertIn("LAUNCH_FAIL", res["flags"])
        self.assertIn("boom-err", res["error"])
        self.assertEqual(len(ledger), 1)

        cfg_exit = {
            "name": "exited-launch",
            "base_url": "http://127.0.0.1:1",
            "model": "mock",
            "launch": [sys.executable, "-c", "pass"],
            "liveness_cmd": [sys.executable, "-c", "import sys; sys.exit(1)"],
            "health_timeout_s": 30,
        }
        t0 = time.monotonic()
        res2, _ = self._run_in_tmp(cfg_exit, reps=1)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertFalse(res2["ok"])
        self.assertIn("LAUNCH_EXITED", res2["flags"])

    def test_equiv_same_and_shifted(self):
        s1, u1 = make_mock_server(logprob_shift=0.0)
        s2, u2 = make_mock_server(logprob_shift=0.0)
        s3, u3 = make_mock_server(logprob_shift=1.0)
        try:
            ok_res = bench.equiv(u1, u2, model="mock", prompts=1, max_tokens=4, max_kl=0.05)
            self.assertTrue(ok_res["ok"])
            self.assertEqual(ok_res["top1_agreement"], 1.0)
            self.assertAlmostEqual(ok_res["mean_kl"], 0.0, places=5)

            bad_res = bench.equiv(u1, u3, model="mock", prompts=1, max_tokens=4, max_kl=0.05)
            self.assertFalse(bad_res["ok"])
            self.assertGreater(bad_res["mean_kl"], 0.5)
        finally:
            for s in (s1, s2, s3):
                s.shutdown()
                s.server_close()

    def test_compare_verdicts(self):
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"
            rows = [
                {"name": "ctl-a", "ok": True, "flags": [], "c1_decode": 50.0, "c4_aggregate": 100.0, "ttft_short_ms": 20.0},
                {"name": "cand-ok", "ok": True, "flags": [], "c1_decode": 55.0, "c4_aggregate": 101.0, "ttft_short_ms": 20.0},
                {"name": "cand-reg", "ok": True, "flags": [], "c1_decode": 55.0, "c4_aggregate": 90.0, "ttft_short_ms": 20.0},
                {"name": "cand-low", "ok": True, "flags": [], "c1_decode": 51.0, "c4_aggregate": 100.0, "ttft_short_ms": 20.0},
                {"name": "cand-flag", "ok": True, "flags": ["LOOP"], "c1_decode": 80.0, "c4_aggregate": 100.0, "ttft_short_ms": 20.0},
                {"name": "ctl-b", "ok": True, "flags": [], "c1_decode": 52.0, "c4_aggregate": 100.0, "ttft_short_ms": 20.0},
            ]
            lp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

            out, code = bench.compare("ctl-a", "cand-ok", "ctl-b", str(lp))
            self.assertEqual((out["verdict"], code), ("ACCEPT", 0))

            out, code = bench.compare("ctl-a", "cand-reg", "ctl-b", str(lp))
            self.assertEqual((out["verdict"], code), ("REJECT", 1))

            out, code = bench.compare("ctl-a", "cand-low", "ctl-b", str(lp))
            self.assertEqual((out["verdict"], code), ("REJECT", 1))

            out, code = bench.compare("ctl-a", "cand-flag", "ctl-b", str(lp))
            self.assertEqual((out["verdict"], code), ("INVALID", 2))


if __name__ == "__main__":
    unittest.main()
