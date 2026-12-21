#!/usr/bin/env python3
"""Streaming tok/s probe for the production-llama router.

Usage: probe.py BASE_URL API_KEY MODEL "prompt" [max_tokens]

Streams one chat completion, measures time-to-first-token and decode tok/s
(tokens streamed between first and last token chunk). Uses stream_options
include_usage when available, else counts token chunks. Prints one JSON line.
"""
import json, sys, time, urllib.request

def main():
    base, key, model, prompt = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    max_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 256
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.time()
    first_tok = None
    chunks = 0
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                d = json.loads(data)
            except json.JSONDecodeError:
                continue
            if d.get("usage"):
                usage = d["usage"]
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if delta.get("content") or delta.get("reasoning_content"):
                if first_tok is None:
                    first_tok = time.time()
                chunks += 1
                last_tok = time.time()
    t_end = time.time()
    tokens = (usage or {}).get("completion_tokens") or chunks
    ttft = (first_tok - t0) if first_tok else None
    decode_s = (last_tok - first_tok) if first_tok else None
    toks = tokens / decode_s if decode_s and decode_s > 0 else None
    print(json.dumps({
        "model": model, "prompt": prompt[:40], "tokens": tokens,
        "chunks": chunks, "finish_reason": finish,
        "ttft_s": round(ttft, 3) if ttft else None,
        "decode_s": round(decode_s, 3) if decode_s else None,
        "decode_tok_s": round(toks, 2) if toks else None,
        "total_s": round(t_end - t0, 3),
    }))

if __name__ == "__main__":
    main()
