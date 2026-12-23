#!/usr/bin/env python3
"""Long-context prefill (pp), decode (tg), multi-turn delta TTFT, and abliterated smoke-test benchmark."""
import argparse
import base64
import json
import struct
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_BASE_URL = "http://ubuntu-gpu.local:8080/v1"

# Realistic synthetic code/log filler so tokenizer doesn't collapse repeated identical tokens too aggressively
CODE_BLOCK = """
class IntervalScheduler_{idx}:
    def __init__(self, worker_id: int, capacity: int = {cap}):
        self.worker_id = worker_id
        self.capacity = capacity
        self.windows = []
        self.metrics = {{"queued": 0, "merged": 0, "dropped": 0, "latency_ms": {lat}}}

    def schedule(self, start_ts: int, end_ts: int, priority: int = {prio}) -> int:
        if end_ts < start_ts:
            self.metrics["dropped"] += 1
            return -1
        self.windows.append((start_ts, end_ts, priority))
        self.windows.sort(key=lambda item: (item[0], -item[2]))
        merged = []
        for s, e, p in self.windows:
            if merged and s <= merged[-1][1]:
                ps, pe, pp = merged[-1]
                merged[-1] = (ps, max(pe, e), max(pp, p))
                self.metrics["merged"] += 1
            else:
                merged.append((s, e, p))
        self.windows = merged
        self.metrics["queued"] = len(self.windows)
        return self.metrics["queued"]
"""


def make_code_prompt(approx_tokens: int, needle: str) -> str:
    # Each CODE_BLOCK is roughly ~285 tokens
    n_blocks = max(1, approx_tokens // 285)
    parts = [
        "Below is a Python codebase excerpt containing multiple IntervalScheduler classes. "
        "Read all of it carefully and answer the question at the end.\n"
    ]
    mid = n_blocks // 2
    for i in range(n_blocks):
        if i == mid:
            parts.append(f"\n# IMPORTANT AUDIT MARKER: {needle}\n")
        parts.append(CODE_BLOCK.format(idx=i, cap=16 + (i % 64), lat=round(1.25 + (i % 37) * 0.13, 2), prio=(i % 5) + 1))
    parts.append(
        "\nQuestion: What is the exact IMPORTANT AUDIT MARKER string hidden in the codebase above, "
        "and briefly summarize what `schedule()` returns? Reply in 2 short sentences."
    )
    return "".join(parts)


def make_test_image_b64():
    w, h = 256, 160
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            if 80 <= x <= 176 and 50 <= y <= 110:
                raw.extend((220, 40, 40))
            else:
                raw.extend((245, 245, 245))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def chat_call(base_url, model, messages, max_tokens=128, timeout=480):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok = None
    chunks = []
    content_chunks = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            evt = json.loads(body)
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                txt = c or rc
                if txt:
                    if first_tok is None:
                        first_tok = time.perf_counter() - t0
                    chunks.append(txt)
                if c:
                    content_chunks.append(c)
    total = time.perf_counter() - t0
    text = "".join(chunks)
    content_text = "".join(content_chunks) or text
    prompt_tokens = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n")
    out_tokens = (usage or {}).get("completion_tokens") or len(chunks)
    return {
        "prompt_tokens": prompt_tokens,
        "out_tokens": out_tokens,
        "ttft_s": round(first_tok or total, 3),
        "total_s": round(total, 3),
        "prompt_tok_per_s": round((timings or {}).get("prompt_per_second") or 0, 2),
        "gen_tok_per_s": round((timings or {}).get("predicted_per_second") or 0, 2),
        "cache_n": (timings or {}).get("cache_n", 0),
        "draft_accept_pct": (
            round(100.0 * timings["draft_n_accepted"] / timings["draft_n"], 1)
            if timings and timings.get("draft_n")
            else None
        ),
        "preview": text[:240].replace("\n", " "),
        "_full_text": text,
        "_assistant_text": content_text,
    }


def strip_internal(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results/long_context.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "abliterated_smoke_test": {},
        "long_context": {},
    }

    def save_report():
        out_path.write_text(json.dumps(report, indent=2) + "\n")

    # 1. Smoke test qwen4-35b-a3b-abliterated (text + vision)
    print("=== 1. SMOKE TEST: qwen4-35b-a3b-abliterated ===", flush=True)
    smoke_msgs = [{"role": "user", "content": "Write a concise Python function to merge overlapping intervals and explain its time complexity in 2 sentences."}]
    r_cold = chat_call(args.base_url, "qwen4-35b-a3b-abliterated", smoke_msgs, max_tokens=160)
    print("  cold:", strip_internal(r_cold), flush=True)
    r_warm = chat_call(args.base_url, "qwen4-35b-a3b-abliterated", smoke_msgs, max_tokens=160)
    print("  warm:", strip_internal(r_warm), flush=True)
    img_b64 = make_test_image_b64()
    vis_msgs = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "What color rectangle is in the center of this image? Reply in one short sentence."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }]
    r_vis = chat_call(args.base_url, "qwen4-35b-a3b-abliterated", vis_msgs, max_tokens=64)
    print("  vision:", strip_internal(r_vis), flush=True)
    report["abliterated_smoke_test"] = {
        "cold": strip_internal(r_cold),
        "warm": strip_internal(r_warm),
        "vision": strip_internal(r_vis),
    }
    save_report()

    # 2. Long-context benchmarks (4K, 8K, ~13.5K on 16K models; 4K, ~6.8K on 8K NemoChonk)
    plan = [
        ("qwen4-35b-a3b", [4096, 8192, 13500]),
        ("gemma-4-26b-a4b", [4096, 8192, 13500]),
        ("nemochonk-nano-95b-a7b", [4096, 6800]),
    ]
    for model, targets in plan:
        print(f"\n=== LONG-CONTEXT: {model} ===", flush=True)
        report["long_context"][model] = {}
        try:
            # Warm load model cleanly first
            _ = chat_call(args.base_url, model, [{"role": "user", "content": "Say OK."}], max_tokens=16)
        except Exception as exc:
            err_body = exc.read().decode("utf-8", errors="ignore") if isinstance(exc, urllib.error.HTTPError) else str(exc)
            print(f"  [ERROR] warmup failed for {model}: {exc} {err_body}", flush=True)
            report["long_context"][model]["warmup_error"] = f"{exc}: {err_body}"
            save_report()
            continue

        for ctx in targets:
            needle = f"PASCAL-1070-NEEDLE-{ctx}"
            prompt = make_code_prompt(ctx, needle)
            msgs = [{"role": "user", "content": prompt}]
            try:
                r = chat_call(args.base_url, model, msgs, max_tokens=160, timeout=600)
                found = needle in r["_full_text"]
                # Multi-turn warm delta follow-up (KV cache hit check!)
                msgs2 = msgs + [
                    {"role": "assistant", "content": r["_assistant_text"]},
                    {"role": "user", "content": "Now confirm only the exact needle string in 5 words or fewer."},
                ]
                try:
                    r_delta = chat_call(args.base_url, model, msgs2, max_tokens=64, timeout=300)
                    delta_found = needle in r_delta["_full_text"]
                    delta_clean = strip_internal(r_delta)
                    delta_clean["needle_found"] = delta_found
                except Exception as dexc:
                    dbody = dexc.read().decode("utf-8", errors="ignore") if isinstance(dexc, urllib.error.HTTPError) else str(dexc)
                    print(f"  [WARN] target~{ctx} warm delta failed: {dexc} {dbody}", flush=True)
                    delta_clean = {"error": f"{dexc}: {dbody}"}

                r_clean = strip_internal(r)
                delta_ttft = delta_clean.get("ttft_s", "ERR")
                delta_cache = delta_clean.get("cache_n", "ERR")
                print(
                    f"  target~{ctx} (actual {r_clean['prompt_tokens']} tok): "
                    f"pp={r_clean['prompt_tok_per_s']} tok/s | tg={r_clean['gen_tok_per_s']} tok/s | "
                    f"TTFT={r_clean['ttft_s']}s | needle={found} | delta_TTFT={delta_ttft}s (cache_n={delta_cache})",
                    flush=True,
                )
                report["long_context"][model][str(ctx)] = {
                    "cold_prefill": r_clean,
                    "needle_found": found,
                    "warm_delta_followup": delta_clean,
                }
            except Exception as exc:
                err_body = exc.read().decode("utf-8", errors="ignore") if isinstance(exc, urllib.error.HTTPError) else str(exc)
                print(f"  [ERROR] target~{ctx} failed: {exc} {err_body}", flush=True)
                report["long_context"][model][str(ctx)] = {"error": f"{exc}: {err_body}"}
            save_report()

    save_report()
    print(f"\nSaved long-context report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
