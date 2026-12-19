#!/usr/bin/env python3
"""Engine-agnostic hill-climb benchmark for any OpenAI-compatible server (vLLM, SGLang, llama.cpp server,
TabbyAPI, MLX-LM server, LM Studio, Ollama's /v1 ...). Standard library only.

  python3 bench.py run configs/NAME.json [--long N] [--mixed L] [--skip-cN] [--reps 6] [--check-prefix-cache]
  python3 bench.py equiv BASE_URL CAND_URL --model M [--cand-model M2] [--prompts 4] [--max-tokens 64] [--max-kl 0.05]
  python3 bench.py compare CTL_A CAND CTL_B [--ledger ledger.jsonl] [--target c1_decode] [--max-regress 0.03]
  python3 bench.py show [ledger.jsonl]

Config (JSON):
  {
    "name": "ctl-a",                              # unique run name (ledger key)
    "base_url": "http://127.0.0.1:8000",
    "model": "my-model",                           # served model name
    "api_key_env": "LLM_API_KEY",                  # optional env var name for Bearer auth
    "metrics_url": "http://127.0.0.1:8000/metrics",# optional Prometheus /metrics endpoint
    "launch": ["docker", "run", "-d", "..."],      # optional; omit to benchmark an already-running server
    "stop":   ["docker", "stop", "-t", "60", "srv"],  # optional; run after a drain wait
    "liveness_cmd": ["kill", "-0", "1234"],        # optional; checked during startup polling
    "stop_timeout_s": 120,                         # optional timeout for stop command
    "health_timeout_s": 900,
    "concurrency": 4,                              # N for the cN test
    "prefill_lengths": [4096, 32768],              # target prompt tokens for cold prefill
    "bust_cache": true,                            # add unique nonce prefix to c1/cN prompts
    "extra_body": {"chat_template_kwargs": {"enable_thinking": false}},  # merged into every request
    "temperature": 0.6,
    "memory": {"cap_gib": 46, "probe": ["bash", "mem.sh", "srv"], "interval_s": 3},  # probe prints bytes
    "require_ac": true                             # refuse to run on battery (Linux / macOS)
  }

Measurements (all token counts come from the server's usage stats, never from streamed chunks):
  startup_s, ttft_short_ms, tokens_per_word, c1_decode (median of --reps), c1_all,
  cN_aggregate (wall clock), cN_per_stream, cN_effective_concurrency,
  prefill_<L> (prompt_tokens / TTFT on a unique cold prompt), long-context needle retrieval (--long),
  mixed decode-under-prefill ITL (--mixed), mem_peak_gib, metrics,
  flags (LOOP, REQ_FAIL, ON_BATTERY, MEM_CAP, LAUNCH_FAIL, LAUNCH_EXITED, PREFIX_CACHE_HIT, SERIALIZED_CN).
Results are appended to ledger.jsonl.
The server is left running after a run (the next run's launch stops it first); stop it yourself when done.
"""
import json, math, os, random, re, statistics, string, subprocess, sys, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = [  # fixed panel: acceptance and speed depend on content, so never randomise these
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()
METRIC_KEYS = (
    "spec_decode_num_accepted_tokens_total",
    "spec_decode_num_draft_tokens_total",
    "gpu_cache_usage_perc",
    "kv_cache_usage_perc",
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def percentile(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def _extract_cached_tokens(usage):
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return details.get("cached_tokens")
    return usage.get("cached_tokens")


def scrape_metrics(url, timeout=5, headers=None):
    """Best-effort Prometheus /metrics scrape for speculative decode and KV cache usage."""
    out = {}
    try:
        req = urllib.request.Request(url, headers=dict(headers or {}))
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
    except Exception:
        return out
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        for key in METRIC_KEYS:
            if re.match(rf"^(?:\w+:)?{re.escape(key)}(?:\{{[^}}]*\}})?\s+", line):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[key] = out.get(key, 0.0) + float(parts[-1])
                    except ValueError:
                        pass
    return out


class Server:
    def __init__(self, cfg):
        self.cfg, self.base = cfg, cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")

    def headers(self, extra=None):
        h = dict(extra or {})
        env_name = self.cfg.get("api_key_env")
        if env_name:
            tok = os.environ.get(env_name)
            if tok:
                h["Authorization"] = f"Bearer {tok}"
        return h

    def get(self, path, timeout=5):
        req = urllib.request.Request(self.base + path, headers=self.headers())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def healthy(self):
        try:
            return bool(self.get("/v1/models").get("data"))
        except Exception:
            return False

    def chat(self, prompt, max_tokens, temperature=None, timeout=7200, on_first_token=None):
        """Stream one chat completion. Returns ttft, decode tok/s, prompt/completion tokens (server usage), and ITL."""
        body = {"model": self.cfg["model"], "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature}
        body.update(self.cfg.get("extra_body", {}))
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=self.headers({"Content-Type": "application/json"}))
        t0 = time.monotonic(); t_first = None; t_prev = None; itls = []; text = []; usage = {}; finish_reason = None
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch.get("finish_reason")
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if piece:
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                            if on_first_token is not None:
                                on_first_token()
                        elif t_prev is not None:
                            itls.append((now - t_prev) * 1000.0)
                        t_prev = now
                        text.append(piece)
        t_end = time.monotonic()
        ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
        if t_first is None:
            t_first = t_end
        decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_end > t_first else None
        return {"ttft": t_first - t0, "decode": decode, "completion_tokens": ct, "prompt_tokens": pt,
                "cached_tokens": _extract_cached_tokens(usage), "finish_reason": finish_reason,
                "itl_p50_ms": round(percentile(itls, 50), 2) if itls else None,
                "itl_p95_ms": round(percentile(itls, 95), 2) if itls else None,
                "itl_max_ms": round(max(itls), 2) if itls else None,
                "wall": t_end - t0, "t0": t0, "t_end": t_end, "text": "".join(text)}

    def chat_logprobs(self, prompt, max_tokens=64, top_logprobs=5, timeout=300):
        """Non-streaming greedy chat completion requesting top_logprobs for equivalence checks."""
        body = {"model": self.cfg["model"], "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "stream": False, "temperature": 0.0,
                "logprobs": True, "top_logprobs": top_logprobs}
        body.update(self.cfg.get("extra_body", {}))
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=self.headers({"Content-Type": "application/json"}))
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def calibrate_tokens_per_word(self):
        """Measure filler word density with two probes (128 and 640 words) so template tokens cancel out."""
        try:
            rng = random.Random(12345)
            p_short = f"[cal-{time.time_ns()}-a] " + " ".join(rng.choice(WORDS) for _ in range(128))
            p_long = f"[cal-{time.time_ns()}-b] " + " ".join(rng.choice(WORDS) for _ in range(640))
            r_short = self.chat(p_short, 1, temperature=0.0)
            r_long = self.chat(p_long, 1, temperature=0.0)
            pt_short, pt_long = r_short.get("prompt_tokens"), r_long.get("prompt_tokens")
            if pt_short and pt_long and pt_long > pt_short + 32:
                return max(0.5, min(6.0, (pt_long - pt_short) / 512.0))
        except Exception:
            pass
        return 1.0


def looping(text, n=8, thresh=0.5, zlib_thresh=0.12):
    """Degenerate-output flag: repeated word n-grams or extreme zlib compressibility (catches !!! / CJK / JSON loops)."""
    raw = text.encode("utf-8", "ignore")
    if len(raw) >= 256 and len(zlib.compress(raw, 6)) / len(raw) < zlib_thresh:
        return True
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3, tokens_per_word=1.0):
    """Unique filler document of ~`tokens` tokens with `needles` retrieval codes at spread depths.
    Default tokens_per_word=1.0 matches the common single-token WORDS list; pass calibrated density when known."""
    rng = random.Random(seed)
    n_words = max(1, int(tokens / max(0.1, tokens_per_word)))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "  # defeats prefix caching
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def _docker_container_name(launch_cmd):
    if not isinstance(launch_cmd, list) or not launch_cmd:
        return None
    if os.path.basename(str(launch_cmd[0])) != "docker":
        return None
    for i, tok in enumerate(launch_cmd):
        if tok == "--name" and i + 1 < len(launch_cmd):
            return str(launch_cmd[i + 1])
        if isinstance(tok, str) and tok.startswith("--name="):
            return tok.split("=", 1)[1]
    return None


def _launch_alive(cfg):
    """Return False if the launched server process/container has clearly exited."""
    liveness_cmd = cfg.get("liveness_cmd")
    if liveness_cmd:
        try:
            return subprocess.run(liveness_cmd, capture_output=True, timeout=10).returncode == 0
        except Exception:
            return False
    cname = _docker_container_name(cfg.get("launch"))
    if cname:
        try:
            p = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cname],
                               capture_output=True, text=True, timeout=10)
            if p.returncode != 0:
                return False
            return p.stdout.strip().lower() == "true"
        except Exception:
            return True
    return True


def on_ac():
    try:
        if sys.platform == "darwin":
            return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        import glob
        vals = [open(p).read().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return not vals or "1" in vals
    except Exception:
        return True


class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg, self.on_trip, self.peak, self.tripped, self.stop = mcfg, on_trip, 0, False, threading.Event()

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2**30
        while not self.stop.wait(self.mcfg.get("interval_s", 3)):
            try:
                b = int(subprocess.run(self.mcfg["probe"], capture_output=True, text=True, timeout=30).stdout.strip() or 0)
            except Exception:
                continue
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()


def _tag_prompt(prompt, bust_cache):
    return f"[run {time.time_ns()}] {prompt}" if bust_cache else prompt


def run(cfg_path, long_ctx=None, mixed_ctx=None, skip_cn=False, reps=6, check_prefix_cache=False):
    with open(cfg_path) as f:
        cfg = json.load(f)
    srv, res, flags = Server(cfg), {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, []
    bust_cache = cfg.get("bust_cache", True)
    metrics_url = cfg.get("metrics_url")
    if cfg.get("require_ac") and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")

    def stop_server():
        if cfg.get("stop"):
            try:
                subprocess.run(cfg["stop"], capture_output=True, timeout=cfg.get("stop_timeout_s", 120))
            except subprocess.TimeoutExpired:
                log("WARNING: stop command timed out")
            stop_deadline = time.monotonic() + 15
            while srv.healthy() and time.monotonic() < stop_deadline:
                time.sleep(0.5)

    watch = MemWatch(cfg["memory"], stop_server) if cfg.get("memory", {}).get("probe") else None
    if cfg.get("launch"):
        stop_server()
        t0 = time.monotonic()
        try:
            subprocess.run(cfg["launch"], check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            detail = (e.stderr or e.stdout or "").strip()[-500:]
            res.update(ok=False, error=f"launch failed (rc={e.returncode}): {detail}")
            flags.append("LAUNCH_FAIL")
            return finish(res, flags, watch)
        if watch:
            watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            elapsed = time.monotonic() - t0
            if watch and watch.tripped:
                res.update(ok=False, error="memory cap exceeded during startup")
                return finish(res, flags, watch)
            if elapsed >= 2.0 and not _launch_alive(cfg):
                res.update(ok=False, error="launched server exited before becoming healthy")
                flags.append("LAUNCH_EXITED")
                return finish(res, flags, watch)
            if time.monotonic() > deadline:
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags, watch)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable and no launch command given")
        if watch:
            watch.start()
    try:
        srv.chat("Say hello.", 16)  # warm-up (not measured)
        r = srv.chat(_tag_prompt("Reply with the single word: ready", bust_cache), 8)
        res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)

        metrics_before = scrape_metrics(metrics_url, headers=srv.headers()) if metrics_url else {}
        c1, c1_itl_p50, c1_itl_max = [], [], []
        for i in range(reps):
            r = srv.chat(_tag_prompt(PROMPTS[i % len(PROMPTS)], bust_cache), 512)
            if r["decode"]:
                c1.append(round(r["decode"], 2))
            if r["itl_p50_ms"] is not None:
                c1_itl_p50.append(r["itl_p50_ms"])
            if r["itl_max_ms"] is not None:
                c1_itl_max.append(r["itl_max_ms"])
            if looping(r["text"]):
                flags.append("LOOP")
        metrics_after = scrape_metrics(metrics_url, headers=srv.headers()) if metrics_url else {}
        if metrics_before or metrics_after:
            delta_acc = (metrics_after.get("spec_decode_num_accepted_tokens_total", 0)
                         - metrics_before.get("spec_decode_num_accepted_tokens_total", 0))
            delta_drf = (metrics_after.get("spec_decode_num_draft_tokens_total", 0)
                         - metrics_before.get("spec_decode_num_draft_tokens_total", 0))
            res["metrics"] = {"before": metrics_before, "after": metrics_after}
            if delta_drf > 0:
                res["metrics"]["spec_accept_rate"] = round(delta_acc / delta_drf, 4)

        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        if c1_itl_p50:
            res["c1_itl_p50_ms"] = round(statistics.median(c1_itl_p50), 2)
        if c1_itl_max:
            res["c1_itl_max_ms"] = round(max(c1_itl_max), 2)
        log("c1 median", res["c1_decode"], c1)

        n = int(cfg.get("concurrency", 4))
        if n > 1 and not skip_cn:
            with ThreadPoolExecutor(n) as ex:
                rs = list(ex.map(lambda i: srv.chat(_tag_prompt(PROMPTS[i % len(PROMPTS)], bust_cache), 512), range(n)))
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            eff_conc = round(sum(x["wall"] for x in rs) / wall, 2) if wall > 0 else 0.0
            res[f"c{n}_aggregate"] = round(toks / wall, 2) if wall > 0 else None
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0, 2) for x in rs]
            res[f"c{n}_effective_concurrency"] = eff_conc
            if eff_conc < max(1.25, 0.65 * n):
                flags.append("SERIALIZED_CN")
                log(f"WARNING: c{n} effective concurrency {eff_conc} < {max(1.25, 0.65 * n):.2f} (requests serialized?)")
            log(f"c{n} aggregate", res[f"c{n}_aggregate"], f"(eff_conc={eff_conc})")

        prefill_lengths = cfg.get("prefill_lengths", [4096, 32768])
        need_docs = bool(prefill_lengths or long_ctx or mixed_ctx)
        tpw = srv.calibrate_tokens_per_word() if need_docs else 1.0
        if need_docs:
            res["tokens_per_word"] = round(tpw, 3)

        first_prefill_prompt = None
        for L in prefill_lengths:
            prompt, _ = document(L, seed=L, tokens_per_word=tpw)
            if first_prefill_prompt is None:
                first_prefill_prompt = prompt
            r = srv.chat(prompt, 1, temperature=0.0)
            res[f"prefill_{L}"] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] and r["ttft"] > 0 else None
            res[f"prefill_{L}_tokens"] = r["prompt_tokens"]
            if r.get("cached_tokens") is not None:
                res[f"prefill_{L}_cached_tokens"] = r["cached_tokens"]
                if r["cached_tokens"] > 0:
                    flags.append("PREFIX_CACHE_HIT")
                    log(f"WARNING: cold prefill ~{L} hit prefix cache ({r['cached_tokens']} cached tokens)")
            log(f"prefill ~{L}", res[f"prefill_{L}"], "tok/s over", r["prompt_tokens"], "tokens")

        if check_prefix_cache and first_prefill_prompt is not None:
            r_warm = srv.chat(first_prefill_prompt, 1, temperature=0.0)
            res["prefix_cache_warm_ttft_ms"] = round(r_warm["ttft"] * 1000, 1)
            res["prefix_cache_warm_cached_tokens"] = r_warm.get("cached_tokens")
            log("prefix cache warm", res["prefix_cache_warm_ttft_ms"], "ms cached=", r_warm.get("cached_tokens"))

        if mixed_ctx:
            prefill_prompt, _ = document(mixed_ctx, seed=919, tokens_per_word=tpw)
            started = threading.Event()
            dec_box = {}

            def _run_decode():
                try:
                    dec_box["r"] = srv.chat(_tag_prompt(PROMPTS[0], bust_cache), 512, on_first_token=started.set)
                except Exception as exc:
                    dec_box["err"] = exc
                    started.set()

            t = threading.Thread(target=_run_decode, daemon=True)
            t.start()
            started.wait(timeout=30)
            r_pre = srv.chat(prefill_prompt, 1, temperature=0.0)
            t.join(timeout=300)
            if "err" in dec_box:
                raise dec_box["err"]
            r_dec = dec_box.get("r") or {}
            res["mixed"] = {
                "prefill_tokens": r_pre.get("prompt_tokens"),
                "decode_tok_s": round(r_dec["decode"], 2) if r_dec.get("decode") else None,
                "itl_p50_ms": r_dec.get("itl_p50_ms"),
                "itl_p95_ms": r_dec.get("itl_p95_ms"),
                "itl_max_ms": r_dec.get("itl_max_ms"),
            }
            log("mixed", res["mixed"])

        if long_ctx:
            prompt, codes = document(long_ctx, seed=7, tokens_per_word=tpw)
            r = srv.chat(prompt, 256, temperature=0.0)
            res["long"] = {"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 1),
                           "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] and r["ttft"] > 0 else None,
                           "decode": r["decode"] and round(r["decode"], 2),
                           "retrieval": f"{sum(c in r['text'] for c in codes)}/{len(codes)}"}
            log("long", res["long"])
        res["ok"] = True
    except Exception as e:
        res.update(ok=False, error=repr(e)); flags.append("REQ_FAIL")
    return finish(res, flags, watch)


def finish(res, flags, watch):
    if watch:
        watch.stop.set()
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
        if watch.tripped:
            flags.append("MEM_CAP"); res["ok"] = False
    if not on_ac():
        flags.append("ON_BATTERY"); res["ok"] = False
    res["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def _kl_from_top_logprobs(p_list, q_list, floor=1e-6):
    """Forward KL D_KL(P || Q) over the union of top-k token logprobs."""
    p_map = {item["token"]: math.exp(item["logprob"]) for item in (p_list or [])}
    q_map = {item["token"]: math.exp(item["logprob"]) for item in (q_list or [])}
    vocab = set(p_map) | set(q_map)
    if not vocab:
        return 0.0, True
    p_sum = sum(p_map.get(k, floor) for k in vocab)
    q_sum = sum(q_map.get(k, floor) for k in vocab)
    kl = 0.0
    for k in vocab:
        pk = p_map.get(k, floor) / p_sum
        qk = q_map.get(k, floor) / q_sum
        kl += pk * math.log(pk / qk)
    p_top = max(p_map, key=p_map.get) if p_map else None
    q_top = max(q_map, key=q_map.get) if q_map else None
    return max(0.0, kl), (p_top == q_top)


def equiv(base_url, cand_url, model, cand_model=None, prompts=4, max_tokens=64, max_kl=0.05, api_key_env=None):
    base_cfg = {"base_url": base_url, "model": model}
    cand_cfg = {"base_url": cand_url, "model": cand_model or model}
    if api_key_env:
        base_cfg["api_key_env"] = api_key_env
        cand_cfg["api_key_env"] = api_key_env
    s_base, s_cand = Server(base_cfg), Server(cand_cfg)
    kls, agree, total = [], 0, 0
    for prompt in PROMPTS[:max(1, prompts)]:
        rb = s_base.chat_logprobs(prompt, max_tokens=max_tokens)
        rc = s_cand.chat_logprobs(prompt, max_tokens=max_tokens)
        cb = ((rb.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
        cc = ((rc.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
        for tb, tc in zip(cb, cc):
            kl, same = _kl_from_top_logprobs(tb.get("top_logprobs"), tc.get("top_logprobs"))
            kls.append(kl)
            agree += int(same)
            total += 1
    mean_kl = round(statistics.mean(kls), 6) if kls else None
    max_pos_kl = round(max(kls), 6) if kls else None
    top1 = round(agree / total, 4) if total else None
    ok = (mean_kl is not None) and (mean_kl <= max_kl)
    out = {"ok": ok, "tokens_compared": total, "mean_kl": mean_kl, "max_kl": max_pos_kl,
           "threshold_kl": max_kl, "top1_agreement": top1}
    print(json.dumps(out, indent=1))
    return out


def compare(ctl_a, cand, ctl_b, ledger_path="ledger.jsonl", target="c1_decode", max_regress=0.03):
    rows = {}
    with open(ledger_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "name" in d:
                rows[d["name"]] = d
    missing = [n for n in (ctl_a, cand, ctl_b) if n not in rows]
    if missing:
        out = {"verdict": "INVALID", "reason": f"missing runs in ledger: {missing}"}
        print(json.dumps(out, indent=1))
        return out, 2
    ra, rc, rb = rows[ctl_a], rows[cand], rows[ctl_b]
    for name, r in ((ctl_a, ra), (cand, rc), (ctl_b, rb)):
        if not r.get("ok") or r.get("flags"):
            out = {"verdict": "INVALID", "reason": f"{name} is not clean (ok={r.get('ok')}, flags={r.get('flags')})"}
            print(json.dumps(out, indent=1))
            return out, 2
    if any(r.get(target) is None for r in (ra, rc, rb)):
        out = {"verdict": "INVALID", "reason": f"target metric {target!r} missing from one or more runs"}
        print(json.dumps(out, indent=1))
        return out, 2
    if not (rc[target] > ra[target] and rc[target] > rb[target]):
        out = {"verdict": "REJECT", "target": target,
               "ctl_a": ra[target], "cand": rc[target], "ctl_b": rb[target],
               "reason": f"{cand} did not beat both neighboring controls on {target}"}
        print(json.dumps(out, indent=1))
        return out, 1
    regressions = []
    # Higher is better: c1_decode, c*_aggregate, prefill_<L>
    hib_keys = {"c1_decode"} | {k for k in (set(ra) & set(rc) & set(rb))
                                if (k.startswith("c") and k.endswith("_aggregate"))
                                or (k.startswith("prefill_") and k[8:].isdigit())}
    for k in sorted(hib_keys - {target}):
        vals = (ra.get(k), rc.get(k), rb.get(k))
        if all(isinstance(v, (int, float)) for v in vals):
            ctl_mean = (ra[k] + rb[k]) / 2.0
            if ctl_mean > 0 and rc[k] < ctl_mean * (1.0 - max_regress):
                regressions.append({"metric": k, "ctl_mean": round(ctl_mean, 3), "cand": rc[k]})
    # Lower is better: ttft_short_ms, startup_s
    for k in ("ttft_short_ms", "startup_s"):
        vals = (ra.get(k), rc.get(k), rb.get(k))
        if all(isinstance(v, (int, float)) for v in vals):
            ctl_mean = (ra[k] + rb[k]) / 2.0
            if ctl_mean > 0 and rc[k] > ctl_mean * (1.0 + max_regress):
                regressions.append({"metric": k, "ctl_mean": round(ctl_mean, 3), "cand": rc[k]})
    if regressions:
        out = {"verdict": "REJECT", "target": target,
               "ctl_a": ra[target], "cand": rc[target], "ctl_b": rb[target],
               "regressions": regressions, "reason": "regressed secondary metric beyond threshold"}
        print(json.dumps(out, indent=1))
        return out, 1
    out = {"verdict": "ACCEPT", "target": target,
           "ctl_a": ra[target], "cand": rc[target], "ctl_b": rb[target],
           "delta_vs_mean_pct": round((rc[target] / ((ra[target] + rb[target]) / 2.0) - 1.0) * 100.0, 2)}
    print(json.dumps(out, indent=1))
    return out, 0


def show(path="ledger.jsonl"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()}, key=lambda k: int(k[8:]))
    keys = ["c1_decode", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        print(d["name"][:24].ljust(24) + "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys) + "  " + ",".join(d.get("flags", [])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "show", "equiv", "compare"):
        sys.exit(__doc__)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if a[0] == "show":
        show(*(a[1:2]))
    elif a[0] == "equiv":
        res = equiv(
            a[1], a[2], model=opt("--model", "default"), cand_model=opt("--cand-model"),
            prompts=int(opt("--prompts", 4)), max_tokens=int(opt("--max-tokens", 64)),
            max_kl=float(opt("--max-kl", 0.05)), api_key_env=opt("--api-key-env"),
        )
        sys.exit(0 if res["ok"] else 1)
    elif a[0] == "compare":
        _, code = compare(
            a[1], a[2], a[3], ledger_path=opt("--ledger", "ledger.jsonl"),
            target=opt("--target", "c1_decode"), max_regress=float(opt("--max-regress", 0.03)),
        )
        sys.exit(code)
    else:
        run(
            a[1],
            long_ctx=int(opt("--long")) if opt("--long") else None,
            mixed_ctx=int(opt("--mixed")) if opt("--mixed") else None,
            skip_cn="--skip-cN" in a,
            reps=int(opt("--reps", 6)),
            check_prefix_cache="--check-prefix-cache" in a,
        )
