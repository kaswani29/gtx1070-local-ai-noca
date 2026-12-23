#!/usr/bin/env python3
"""Strictly sequential novel-prompt + -lm none vs -lm auto benchmark on build-winner (port 5999)."""
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from benchmark_long_context import chat_call, make_code_prompt, strip_internal

SSH_TARGET = "ubuntu-gpu"
SSH_KEY = os.path.expanduser("~/.ssh/id_ed25519_ubuntu_gpu")
PORT = 5999
BASE_URL = f"http://ubuntu-gpu.local:{PORT}/v1"
HEALTH_URL = f"http://ubuntu-gpu.local:{PORT}/health"
BINARY = "/opt/llama-cpp/llama-server"
OUT_PATH = Path(__file__).resolve().parent / "results/novel_prompt_winner.json"

# 3 genuinely distinct coding/reasoning prompts — NEVER repeated within an arm!
NOVEL_PROMPTS = [
    (
        "p1_intervals",
        "Write a concise Python function to merge overlapping intervals and explain its time complexity in 2 sentences.",
    ),
    (
        "p2_sql_dau",
        "Write a PostgreSQL query using window functions to compute rolling 7-day active users (7d DAU) per calendar day "
        "from an events(user_id, event_ts) table, and explain how it handles days with zero events in 2 sentences.",
    ),
    (
        "p3_asyncio_pool",
        "Write a Python asyncio rate-limited worker pool (at most N concurrent tasks and at most R task starts per second) "
        "with graceful shutdown on SIGINT, and briefly note one common concurrency pitfall in 2 sentences.",
    ),
]


def ssh_run(cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-i", SSH_KEY, "-o", "ConnectTimeout=10", SSH_TARGET, cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def sample_remote_mem() -> dict:
    try:
        res = ssh_run(
            "nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,power.draw "
            "--format=csv,noheader,nounits && free -m | awk '/^Mem:/ {print $3, $2, $7}'",
            timeout=15,
        )
        lines = res.stdout.strip().splitlines()
        gpu = [x.strip() for x in lines[0].split(",")]
        ram = lines[1].split()
        return {
            "vram_used_mib": int(gpu[0]),
            "vram_total_mib": int(gpu[1]),
            "gpu_temp_c": int(gpu[2]),
            "gpu_power_w": float(gpu[3]) if gpu[3] != "[N/A]" else None,
            "ram_used_mib": int(ram[0]),
            "ram_total_mib": int(ram[1]),
            "ram_avail_mib": int(ram[2]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def kill_port_server():
    ssh_run(f"pkill -f 'llama-server.*--port {PORT}' || true; sleep 2", timeout=20)


def start_server(name: str, args: list[str], startup_timeout: int = 480) -> tuple[bool, float, str, str]:
    kill_port_server()
    log_path = f"/tmp/novel_winner_{name}.log"
    cmd_str = " ".join(shlex.quote(a) for a in args)
    launch = (
        f"rm -f {shlex.quote(log_path)}; "
        f"CUDA_CACHE_PATH=/home/ubuntu/ai/nv_cache CUDA_CACHE_MAXSIZE=2147483648 "
        f"nohup {BINARY} {cmd_str} > {shlex.quote(log_path)} 2>&1 < /dev/null & "
        f"echo $!"
    )
    res = ssh_run(launch, timeout=20)
    if res.returncode != 0:
        return False, 0.0, log_path, f"ssh launch failed: {res.stderr.strip()}"
    pid = res.stdout.strip().splitlines()[-1]
    t0 = time.perf_counter()

    while time.perf_counter() - t0 < startup_timeout:
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=3) as resp:
                if resp.status == 200:
                    return True, round(time.perf_counter() - t0, 2), log_path, ""
        except Exception:
            pass

        chk = ssh_run(f"kill -0 {shlex.quote(pid)} 2>/dev/null && echo ALIVE || echo DEAD", timeout=15)
        if "DEAD" in chk.stdout:
            tail = ssh_run(f"tail -n 60 {shlex.quote(log_path)}", timeout=15).stdout
            return False, round(time.perf_counter() - t0, 2), log_path, f"server exited early:\n{tail}"
        time.sleep(2.5)

    tail = ssh_run(f"tail -n 60 {shlex.quote(log_path)}", timeout=15).stdout
    kill_port_server()
    return False, round(time.perf_counter() - t0, 2), log_path, f"startup timed out after {startup_timeout}s:\n{tail}"


def inspect_server_logs(log_path: str) -> dict:
    cmd = (
        f"grep -iE 'look up and fill|within the graph|moe cache|loop priority|load_mode|mmap|"
        f"offloaded|fit_params|draft-|speculative|CUDA0|cpu_share|ncmoe|fattn' "
        f"{shlex.quote(log_path)} | head -n 60 || true"
    )
    res = ssh_run(cmd, timeout=20)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    full_joined = "\n".join(lines).lower()
    return {
        "in_graph_moe_cache": "look up and fill the cache within the graph" in full_joined,
        "loop_priority_enabled": "moe cache loop priority enabled" in full_joined,
        "highlights": lines,
    }


def run_arm(name: str, model_label: str, args: list[str], long_ctx_target: int) -> dict:
    print(f"\n==================== {name} ({model_label}) ====================", flush=True)
    print("  args:", " ".join(args), flush=True)
    ok, load_s, log_path, err = start_server(name, args)
    if not ok:
        print(f"  [FAILED TO START] ({load_s}s): {err[:500]}", flush=True)
        return {
            "status": "failed_start",
            "model_label": model_label,
            "load_s": load_s,
            "args": args,
            "error": err[-2500:],
        }

    print(f"  server ready in {load_s}s", flush=True)
    log_info = inspect_server_logs(log_path)
    print(
        f"  log flags: in_graph_moe_cache={log_info['in_graph_moe_cache']} "
        f"loop_priority_enabled={log_info['loop_priority_enabled']}",
        flush=True,
    )
    for ln in log_info["highlights"]:
        if any(k in ln.lower() for k in ("within the graph", "loop priority", "moe cache", "offloaded", "fit_params", "speculative")):
            print(f"    LOG: {ln}", flush=True)

    entry = {
        "status": "ok",
        "model_label": model_label,
        "binary": BINARY,
        "load_s": load_s,
        "args": args,
        "log_checks": log_info,
        "novel_prompts": [],
    }

    try:
        # 1. Three completely distinct novel prompts (NEVER repeated!)
        for pid, prompt_text in NOVEL_PROMPTS:
            r = chat_call(
                BASE_URL,
                "local",
                [{"role": "user", "content": prompt_text}],
                max_tokens=160,
                timeout=300,
            )
            r_clean = strip_internal(r)
            r_clean["prompt_id"] = pid
            entry["novel_prompts"].append(r_clean)
            print(
                f"  [{pid:15s}] pp={r['prompt_tok_per_s']:6.2f}  tg={r['gen_tok_per_s']:6.2f} tok/s  "
                f"ttft={r['ttft_s']:5.2f}s  out={r['out_tokens']:3d}  cache_n={r['cache_n']:3d}  "
                f"accept={r['draft_accept_pct']}%",
                flush=True,
            )

        tgs = [x["gen_tok_per_s"] for x in entry["novel_prompts"]]
        pps = [x["prompt_tok_per_s"] for x in entry["novel_prompts"]]
        ttfts = [x["ttft_s"] for x in entry["novel_prompts"]]
        accepts = [x["draft_accept_pct"] for x in entry["novel_prompts"] if x["draft_accept_pct"] is not None]
        entry["novel_mean_tg"] = round(statistics.mean(tgs), 2)
        entry["novel_median_tg"] = round(statistics.median(tgs), 2)
        entry["novel_min_tg"] = round(min(tgs), 2)
        entry["novel_max_tg"] = round(max(tgs), 2)
        entry["novel_mean_pp"] = round(statistics.mean(pps), 2)
        entry["novel_mean_ttft_s"] = round(statistics.mean(ttfts), 3)
        entry["novel_mean_accept_pct"] = round(statistics.mean(accepts), 1) if accepts else None

        # Sample GPU VRAM / power / host RAM right after novel prompts
        entry["memory"] = sample_remote_mem()
        print(
            f"  NOVEL SUMMARY: mean={entry['novel_mean_tg']:.2f}  median={entry['novel_median_tg']:.2f}  "
            f"range=[{entry['novel_min_tg']:.2f}, {entry['novel_max_tg']:.2f}] tok/s  "
            f"accept={entry['novel_mean_accept_pct']}%  mem={entry['memory']}",
            flush=True,
        )

        # 2. Long-context needle-in-a-haystack + warm KV-cache delta follow-up
        needle = f"NOVEL-WIN-NEEDLE-{long_ctx_target}"
        lc_prompt = make_code_prompt(long_ctx_target, needle)
        lc1 = chat_call(
            BASE_URL,
            "local",
            [{"role": "user", "content": lc_prompt}],
            max_tokens=128,
            timeout=600,
        )
        found1 = needle in lc1["_full_text"]
        print(
            f"  [long {lc1['prompt_tokens']} tok] pp={lc1['prompt_tok_per_s']:6.2f}  "
            f"tg={lc1['gen_tok_per_s']:6.2f} tok/s  ttft={lc1['ttft_s']:5.2f}s  "
            f"needle={found1}  accept={lc1['draft_accept_pct']}%",
            flush=True,
        )

        # Warm delta follow-up turn
        lc2 = chat_call(
            BASE_URL,
            "local",
            [
                {"role": "user", "content": lc_prompt},
                {"role": "assistant", "content": lc1["_assistant_text"]},
                {"role": "user", "content": "Repeat only the exact IMPORTANT AUDIT MARKER string in 5 words or fewer."},
            ],
            max_tokens=32,
            timeout=300,
        )
        found2 = needle in lc2["_full_text"]
        print(
            f"  [long delta     ] ttft={lc2['ttft_s']:5.2f}s  cache_n={lc2['cache_n']}  "
            f"tg={lc2['gen_tok_per_s']:6.2f} tok/s  needle={found2}  accept={lc2['draft_accept_pct']}%",
            flush=True,
        )
        entry["long_context"] = {
            "target_tokens": long_ctx_target,
            "cold_prefill": strip_internal(lc1),
            "needle_found": found1,
            "warm_delta_followup": {**strip_internal(lc2), "needle_found": found2},
        }
        entry["memory_after_lc"] = sample_remote_mem()

        # Re-inspect logs after inference in case any MoE cache stats were printed post-load
        entry["log_checks_post"] = inspect_server_logs(log_path)
    except Exception as exc:
        print(f"  [ERROR DURING BENCH] {exc}", flush=True)
        entry["status"] = "error"
        entry["error"] = str(exc)
    finally:
        kill_port_server()

    return entry


def main():
    common = [
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "-ngl", "99",
        "--fit", "on",
        "--fit-target", "256",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-np", "1",
        "-t", "4",
        "--jinja",
    ]

    qwen4_base = [
        "-m", "/home/ubuntu/ai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "--mmproj", "/home/ubuntu/ai/models/qwen4-35b-a3b/mmproj-F16.gguf",
        "--no-mmproj-offload",
        *common,
        "-c", "16384",
        "-md", "/home/ubuntu/ai/models/qwen4-35b-a3b/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
    ]

    arms = [
        # Qwen4-35B-A3B: Arm A (-lm auto + moe-cache 4000 + dflash)
        (
            "qwen4_armA_lm_auto_dflash",
            "Qwen4-35B-A3B",
            [*qwen4_base, "--cpu-moe", "--moe-cache-mib", "4000", "-lm", "auto", "--spec-type", "draft-dflash"],
            8000,
        ),
        # Qwen4-35B-A3B: Arm B (-lm none + moe-cache 4000 + dflash)
        (
            "qwen4_armB_lm_none_dflash",
            "Qwen4-35B-A3B",
            [*qwen4_base, "--cpu-moe", "--moe-cache-mib", "4000", "-lm", "none", "--spec-type", "draft-dflash"],
            8000,
        ),
        # Qwen4-35B-A3B: Arm C (-ncmoe 33 + -lm none + dflash)
        (
            "qwen4_armC_ncmoe33_lm_none_dflash",
            "Qwen4-35B-A3B",
            [*qwen4_base, "-ncmoe", "33", "-lm", "none", "--spec-type", "draft-dflash"],
            8000,
        ),
        # Qwen4-35B-A3B: Arm D (-lm none + moe-cache 4000 + dflash,ngram-cache)
        (
            "qwen4_armD_lm_none_dflash_ngram",
            "Qwen4-35B-A3B",
            [*qwen4_base, "--cpu-moe", "--moe-cache-mib", "4000", "-lm", "none", "--spec-type", "draft-dflash,ngram-cache"],
            8000,
        ),
        # Gemma-4-26B-A4B-it (-ncmoe 20 -lm none + draft-mtp)
        (
            "gemma4_ncmoe20_lm_none_mtp",
            "Gemma-4-26B-A4B-it",
            [
                "-m", "/home/ubuntu/ai/models/gemma-4-26b-a4b/gemma-4-26B-A4B-it-ultra-uncensored-heretic-Q4_K_M.gguf",
                "--mmproj", "/home/ubuntu/ai/models/gemma-4-26b-a4b/gemma-4-26B-A4B-it-mmproj-BF16.gguf",
                "--no-mmproj-offload",
                *common,
                "-c", "16384",
                "-ncmoe", "20",
                "-lm", "none",
                "--spec-type", "draft-mtp",
                "-md", "/home/ubuntu/ai/models/gemma-4-26b-a4b/mtp-gemma-4-26B-A4B-it.gguf",
            ],
            8000,
        ),
        # Inkling-2-Mini (--cpu-moe --moe-cache-mib 3600 --moe-cache-cpu-share 0.95 -lm none --spec-type draft-dspark)
        (
            "inkling_cache3600_lm_none_dspark",
            "Inkling-2-Mini",
            [
                "-m", "/home/ubuntu/ai/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf",
                "--mmproj", "/home/ubuntu/ai/models/inkling-2-mini/mmproj-BF16.gguf",
                "--no-mmproj-offload",
                *common,
                "-c", "16384",
                "--cpu-moe",
                "--moe-cache-mib", "3600",
                "--moe-cache-cpu-share", "0.95",
                "-lm", "none",
                "--spec-type", "draft-dspark",
                "-md", "/home/ubuntu/ai/models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf",
            ],
            8000,
        ),
        # NemoChonk-Nano-95B-A7B (--cpu-moe --moe-cache-mib 2400 --moe-cache-cpu-share 0.95 -lm none)
        (
            "nemochonk_cache2400_lm_none",
            "NemoChonk-Nano-95B-A7B",
            [
                "-m", "/home/ubuntu/ai/models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-Abliterated-UD-Q2_K_XL.gguf",
                "--mmproj", "/home/ubuntu/ai/models/nemochonk-nano-95b-a7b/mmproj-F16.gguf",
                "--no-mmproj-offload",
                *common,
                "-c", "8192",
                "--cpu-moe",
                "--moe-cache-mib", "2400",
                "--moe-cache-cpu-share", "0.95",
                "-lm", "none",
            ],
            6000,
        ),
    ]

    ver_out = ssh_run(f"{BINARY} --version 2>&1 | tail -n 3", timeout=15).stdout.strip()
    results = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "ubuntu-gpu (ubuntu-gpu.local, EVGA GTX 1070 8GB sm_61, i5-6500 Skylake AVX2)",
        "binary": BINARY,
        "binary_version": ver_out,
        "methodology": "3 distinct novel coding/reasoning prompts (never repeated, temp=0.0, max_tokens=160) + 1 long-context needle-in-a-haystack (8K/6K) + warm KV delta follow-up",
        "novel_prompts": [{"id": pid, "prompt": txt} for pid, txt in NOVEL_PROMPTS],
        "arms": {},
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for name, label, args, lc_target in arms:
        results["arms"][name] = run_arm(name, label, args, lc_target)
        results["updated_utc"] = datetime.now(timezone.utc).isoformat()
        OUT_PATH.write_text(json.dumps(results, indent=2))
        print(f"  saved incremental -> {OUT_PATH}", flush=True)

    print("\n=== ALL 7 ARMS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
