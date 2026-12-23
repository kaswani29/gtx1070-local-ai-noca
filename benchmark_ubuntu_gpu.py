#!/usr/bin/env python3
"""Reproducible benchmark suite for headless ubuntu-gpu (GTX 1070 + 48 GB RAM) via llama-swap."""
import argparse
import base64
import json
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_BASE_URL = "http://ubuntu-gpu.local:8080/v1"

# Per-model benchmark defaults (all support text + native vision)
MODEL_SPECS = {
    "qwen4-35b-a3b": {"max_tokens": 160, "warm_runs": 3, "extra": None, "vision": True},
    "muse-glimmer-1.5-30b": {"max_tokens": 120, "warm_runs": 2, "extra": {"reasoning_effort": "low"}, "vision": True},
    "inkling-2-mini": {"max_tokens": 160, "warm_runs": 3, "extra": None, "vision": True},
    "gemma-4-26b-a4b": {"max_tokens": 160, "warm_runs": 3, "extra": None, "vision": True},
    "nemochonk-nano-95b-a7b": {"max_tokens": 160, "warm_runs": 3, "extra": None, "vision": True},
}


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def sample_remote_mem(ssh_host="ubuntu-gpu"):
    if not ssh_host:
        return {}
    if ssh_host.startswith("-") or any(c.isspace() for c in ssh_host):
        return {"error": "invalid ssh_host"}
    try:
        out = subprocess.check_output(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                "--",
                ssh_host,
                "nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits && free -m | awk '/^Mem:/ {print $3, $2, $7}'",
            ],
            text=True,
            timeout=10,
        ).strip().splitlines()
        gpu = [x.strip() for x in out[0].split(",")]
        ram = out[1].split()
        return {
            "vram_used_mib": int(gpu[0]),
            "vram_total_mib": int(gpu[1]),
            "gpu_temp_c": int(gpu[2]),
            "gpu_power_w": float(gpu[3]) if gpu[3] != "[N/A]" else None,
            "ram_used_mib": int(ram[0]),
            "ram_total_mib": int(ram[1]),
            "ram_avail_mib": int(ram[2]),
        }
    except Exception as e:
        return {"error": str(e)}


def stream_chat(base_url, model, messages, max_tokens=160, extra=None, timeout=600):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok = None
    content_chunks = []
    reasoning_chunks = []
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
            if "usage" in evt and evt["usage"]:
                usage = evt["usage"]
            if "timings" in evt and evt["timings"]:
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c or r:
                    if first_tok is None:
                        first_tok = time.perf_counter() - t0
                    if c:
                        content_chunks.append(c)
                    if r:
                        reasoning_chunks.append(r)
    total = time.perf_counter() - t0
    text = "".join(content_chunks) or "".join(reasoning_chunks)
    out_tokens = (usage or {}).get("completion_tokens") or (len(content_chunks) + len(reasoning_chunks))
    gen_time = max(total - (first_tok or 0.0), 1e-6)
    tps = (
        timings.get("predicted_per_second")
        if timings and timings.get("predicted_per_second")
        else out_tokens / gen_time
    )
    prompt_tps = (timings or {}).get("prompt_per_second")
    draft_n = (timings or {}).get("draft_n")
    draft_accepted = (timings or {}).get("draft_n_accepted")
    res = {
        "ttft_s": round(first_tok or total, 3),
        "total_s": round(total, 3),
        "out_tokens": out_tokens,
        "tok_per_s": round(tps, 2),
        "prompt_tok_per_s": round(prompt_tps, 2) if prompt_tps else None,
        "preview": text[:180].replace("\n", " "),
    }
    if draft_n:
        res["draft_n"] = draft_n
        res["draft_accepted"] = draft_accepted
        res["draft_accept_pct"] = round(100.0 * draft_accepted / draft_n, 1)
    return res


def make_test_image_b64():
    """Zero-dependency 256x160 PNG with a red button centered at (128, 80) on light gray."""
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
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--models", nargs="*", help="Subset of model IDs to benchmark (default: all available)")
    ap.add_argument("--ssh-host", default="ubuntu-gpu", help="SSH host for VRAM/RAM sampling (empty to disable)")
    ap.add_argument("--label", default="baseline", help="Benchmark label (e.g. baseline, optimized)")
    ap.add_argument("--out", help="Optional JSON file path to save results")
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()

    print(f"Checking {args.base_url}/models ...")
    models_resp = get_json(f"{args.base_url}/models")
    available = [m["id"] for m in models_resp.get("data", [])]
    print("Available models:", available)

    targets = args.models if args.models else [m for m in MODEL_SPECS if m in available]
    text_prompt = [
        {
            "role": "user",
            "content": "Write a concise Python function to merge overlapping intervals and explain its time complexity in 2 sentences.",
        }
    ]
    img_b64 = make_test_image_b64()
    vis_prompt = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What color rectangle is in the center of this image, and roughly where is its center? Reply in one short sentence.",
                },
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ],
        }
    ]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "base_url": args.base_url,
        "results": {},
    }

    for m in targets:
        spec = MODEL_SPECS.get(m, {"max_tokens": 160, "warm_runs": 3, "extra": None, "vision": True})
        print(f"\n================ {m} ({args.label}) ================")
        warm = stream_chat(args.base_url, m, text_prompt, max_tokens=spec["max_tokens"], extra=spec["extra"])
        print("  cold/warmup:", warm)
        mem = sample_remote_mem(args.ssh_host)
        print("  memory:", mem)

        runs = []
        for i in range(1, spec["warm_runs"] + 1):
            r = stream_chat(args.base_url, m, text_prompt, max_tokens=spec["max_tokens"], extra=spec["extra"])
            runs.append(r)
            draft_info = f" | draft_acc={r['draft_accept_pct']}%" if "draft_accept_pct" in r else ""
            print(
                f"  warm run {i}: TTFT={r['ttft_s']}s | total={r['total_s']}s | "
                f"{r['out_tokens']} tok | {r['tok_per_s']} tok/s | prompt={r['prompt_tok_per_s']} tok/s{draft_info}"
            )

        med_tps = round(statistics.median(r["tok_per_s"] for r in runs), 2)
        med_ttft = round(statistics.median(r["ttft_s"] for r in runs), 3)
        ptps_vals = [r["prompt_tok_per_s"] for r in runs if r["prompt_tok_per_s"]]
        med_ptps = round(statistics.median(ptps_vals), 2) if ptps_vals else None
        print(f"  MEDIAN {m}: {med_tps} tok/s | prompt {med_ptps} tok/s | TTFT {med_ttft}s")

        vis_res = None
        if spec.get("vision") and not args.skip_vision:
            try:
                vis_res = stream_chat(args.base_url, m, vis_prompt, max_tokens=80, extra=spec["extra"])
                print(
                    f"  vision run: TTFT={vis_res['ttft_s']}s | total={vis_res['total_s']}s | "
                    f"{vis_res['tok_per_s']} tok/s | reply={vis_res['preview']}"
                )
            except Exception as e:
                vis_res = {"error": str(e)}
                print(f"  vision run ERROR: {e}")

        report["results"][m] = {
            "cold_warmup": warm,
            "warm_runs": runs,
            "median_tok_per_s": med_tps,
            "median_prompt_tok_per_s": med_ptps,
            "median_ttft_s": med_ttft,
            "memory": mem,
            "vision": vis_res,
        }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
