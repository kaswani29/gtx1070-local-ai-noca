#!/usr/bin/env python3
"""Sequential bonus tuning sweep on ubuntu-gpu (port 5999, llama-swap stopped)."""
import json
import shlex
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from benchmark_long_context import chat_call, make_code_prompt, strip_internal

SSH_HOST = "ubuntu-gpu"
PORT = 5999
BASE_URL = f"http://ubuntu-gpu.local:{PORT}/v1"
HEALTH_URL = f"http://ubuntu-gpu.local:{PORT}/health"
OUT_PATH = Path(__file__).resolve().parent / "results/bonus_tuning.json"

SHORT_PROMPT = [
    {
        "role": "user",
        "content": "Write a concise Python function to merge overlapping intervals and explain its time complexity in 2 sentences.",
    }
]


def ssh_run(cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", SSH_HOST, cmd],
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


def start_server(name: str, args: list[str], startup_timeout: int = 360) -> tuple[bool, float, str]:
    kill_port_server()
    log_path = f"/tmp/bonus_tuning_{name}.log"
    cmd_str = " ".join(shlex.quote(a) for a in args)
    launch = (
        f"rm -f {shlex.quote(log_path)}; "
        f"CUDA_CACHE_PATH=/home/ubuntu/ai/nv_cache CUDA_CACHE_MAXSIZE=2147483648 "
        f"nohup /opt/llama-cpp/llama-server {cmd_str} > {shlex.quote(log_path)} 2>&1 < /dev/null & "
        f"echo $!"
    )
    res = ssh_run(launch, timeout=20)
    if res.returncode != 0:
        return False, 0.0, f"ssh launch failed: {res.stderr.strip()}"
    pid = res.stdout.strip().splitlines()[-1]
    t0 = time.perf_counter()

    while time.perf_counter() - t0 < startup_timeout:
        # Check health endpoint
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=3) as resp:
                if resp.status == 200:
                    return True, round(time.perf_counter() - t0, 2), ""
        except Exception:
            pass

        # Check if remote process already died (OOM / invalid flag)
        chk = ssh_run(f"kill -0 {shlex.quote(pid)} 2>/dev/null && echo ALIVE || echo DEAD", timeout=15)
        if "DEAD" in chk.stdout:
            tail = ssh_run(f"tail -n 40 {shlex.quote(log_path)}", timeout=15).stdout
            return False, round(time.perf_counter() - t0, 2), f"server exited early:\n{tail}"
        time.sleep(2.5)

    tail = ssh_run(f"tail -n 40 {shlex.quote(log_path)}", timeout=15).stdout
    kill_port_server()
    return False, round(time.perf_counter() - t0, 2), f"startup timed out after {startup_timeout}s:\n{tail}"


def run_config(name: str, args: list[str], long_ctx_target: int) -> dict:
    print(f"\n================ {name} ================", flush=True)
    print("  args:", " ".join(args), flush=True)
    ok, load_s, err = start_server(name, args)
    if not ok:
        print(f"  [FAILED TO START] ({load_s}s): {err[:400]}", flush=True)
        return {
            "status": "failed_start",
            "load_s": load_s,
            "args": args,
            "error": err[-2000:],
        }

    print(f"  server ready in {load_s}s", flush=True)
    entry = {
        "status": "ok",
        "load_s": load_s,
        "args": args,
    }
    try:
        # 1. Cold warmup + 2 warm short runs
        cold = chat_call(BASE_URL, "local", SHORT_PROMPT, max_tokens=160, timeout=480)
        entry["short_cold"] = strip_internal(cold)
        print(
            f"  short cold: tg={cold['gen_tok_per_s']} tok/s | pp={cold['prompt_tok_per_s']} | "
            f"TTFT={cold['ttft_s']}s | draft_acc={cold['draft_accept_pct']}",
            flush=True,
        )

        warm_runs = []
        for i in range(1, 3):
            w = chat_call(BASE_URL, "local", SHORT_PROMPT, max_tokens=160, timeout=300)
            w_clean = strip_internal(w)
            warm_runs.append(w_clean)
            print(
                f"  short warm {i}: tg={w_clean['gen_tok_per_s']} tok/s | pp={w_clean['prompt_tok_per_s']} | "
                f"TTFT={w_clean['ttft_s']}s | draft_acc={w_clean['draft_accept_pct']}",
                flush=True,
            )

        entry["short_warm_runs"] = warm_runs
        entry["short_warm_mean_tg"] = round(statistics.mean(r["gen_tok_per_s"] for r in warm_runs), 2)
        entry["short_warm_max_tg"] = round(max(r["gen_tok_per_s"] for r in warm_runs), 2)
        entry["memory"] = sample_remote_mem()
        print("  memory:", entry["memory"], flush=True)

        # 2. Long-context check (~8K for 16K models, ~6.8K for 8K NemoChonk)
        needle = f"BONUS-NEEDLE-{name.upper()}-{long_ctx_target}"
        prompt = make_code_prompt(long_ctx_target, needle)
        msgs = [{"role": "user", "content": prompt}]
        try:
            lc = chat_call(BASE_URL, "local", msgs, max_tokens=160, timeout=600)
            found = needle in lc["_full_text"]
            msgs2 = msgs + [
                {"role": "assistant", "content": lc["_assistant_text"]},
                {"role": "user", "content": "Now confirm only the exact needle string in 5 words or fewer."},
            ]
            try:
                lc_delta = chat_call(BASE_URL, "local", msgs2, max_tokens=64, timeout=300)
                lc_delta_clean = strip_internal(lc_delta)
                lc_delta_clean["needle_found"] = needle in lc_delta["_full_text"]
            except Exception as dexc:
                dbody = dexc.read().decode("utf-8", errors="ignore") if isinstance(dexc, urllib.error.HTTPError) else str(dexc)
                lc_delta_clean = {"error": f"{dexc}: {dbody}"}

            lc_clean = strip_internal(lc)
            entry["long_context"] = {
                "target": long_ctx_target,
                "cold_prefill": lc_clean,
                "needle_found": found,
                "warm_delta_followup": lc_delta_clean,
            }
            print(
                f"  long-ctx target~{long_ctx_target} (actual {lc_clean['prompt_tokens']} tok): "
                f"pp={lc_clean['prompt_tok_per_s']} tok/s | tg={lc_clean['gen_tok_per_s']} tok/s | "
                f"TTFT={lc_clean['ttft_s']}s | needle={found} | draft_acc={lc_clean['draft_accept_pct']} | "
                f"delta_TTFT={lc_delta_clean.get('ttft_s', 'ERR')}s (delta_tg={lc_delta_clean.get('gen_tok_per_s', 'ERR')})",
                flush=True,
            )
        except Exception as exc:
            body = exc.read().decode("utf-8", errors="ignore") if isinstance(exc, urllib.error.HTTPError) else str(exc)
            print(f"  [WARN] long-ctx failed: {exc} {body}", flush=True)
            entry["long_context"] = {"target": long_ctx_target, "error": f"{exc}: {body}"}

        # Capture last log lines mentioning moe-cache or speculative stats if useful
        tail = ssh_run(f"grep -iE 'moe|cache|spec|oom|error' /tmp/bonus_tuning_{shlex.quote(name)}.log | tail -n 20", timeout=15)
        entry["log_highlights"] = tail.stdout.strip().splitlines()[-15:]
    except Exception as exc:
        body = exc.read().decode("utf-8", errors="ignore") if isinstance(exc, urllib.error.HTTPError) else str(exc)
        print(f"  [ERROR] runtime error: {exc} {body}", flush=True)
        entry["status"] = "runtime_error"
        entry["error"] = f"{exc}: {body}"
    finally:
        kill_port_server()

    return entry


def main():
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "port": PORT,
        "baselines_for_comparison": {
            "qwen4_short_tg": 32.19,
            "qwen4_8k_pp": 204.71,
            "qwen4_8k_tg": 8.02,
            "inkling_short_tg": 17.95,
            "nemochonk_short_tg": 14.50,
            "nemochonk_6800_pp": 133.92,
            "nemochonk_6800_tg": 13.25,
        },
        "configs": {},
    }

    def save():
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")

    common_host = ["--host", "0.0.0.0", "--port", str(PORT)]

    # 1. qwen4_cpu_share_095
    qwen4_base = [
        "-m", "/home/ubuntu/ai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "--mmproj", "/home/ubuntu/ai/models/qwen4-35b-a3b/mmproj-F16.gguf",
        "--no-mmproj-offload",
        *common_host,
        "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4000",
        "--fit", "on", "--fit-target", "256",
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1", "-c", "16384", "-t", "4", "--jinja",
    ]
    r1 = run_config(
        "qwen4_cpu_share_095",
        qwen4_base + [
            "--moe-cache-cpu-share", "0.95",
            "--spec-type", "draft-dflash",
            "-md", "/home/ubuntu/ai/models/qwen4-35b-a3b/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
        ],
        long_ctx_target=8192,
    )
    report["configs"]["qwen4_cpu_share_095"] = r1
    save()

    # Decide if #1 helped for #2
    qwen4_095_helped = (
        r1.get("status") == "ok"
        and (
            r1.get("short_warm_mean_tg", 0) > 32.19
            or (
                r1.get("short_warm_mean_tg", 0) >= 31.8
                and r1.get("long_context", {}).get("cold_prefill", {}).get("gen_tok_per_s", 0) > 8.5
            )
        )
    )
    print(f"\n  [Decision] qwen4_cpu_share_095 helped? {qwen4_095_helped}", flush=True)

    # 2. qwen4_dflash_ngram
    q2_args = list(qwen4_base)
    if qwen4_095_helped:
        q2_args += ["--moe-cache-cpu-share", "0.95"]
    q2_args += [
        "--spec-type", "draft-dflash,ngram-cache",
        "-md", "/home/ubuntu/ai/models/qwen4-35b-a3b/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
    ]
    r2 = run_config("qwen4_dflash_ngram", q2_args, long_ctx_target=8192)
    report["configs"]["qwen4_dflash_ngram"] = r2
    save()

    # 3. inkling_cpu_share_095
    inkling_args = [
        "-m", "/home/ubuntu/ai/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "--mmproj", "/home/ubuntu/ai/models/inkling-2-mini/mmproj-BF16.gguf",
        "--no-mmproj-offload",
        *common_host,
        "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "3600", "--moe-cache-cpu-share", "0.95",
        "--fit", "on", "--fit-target", "256",
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1", "-c", "16384", "-t", "4", "--jinja",
        "--spec-type", "draft-dspark",
        "-md", "/home/ubuntu/ai/models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf",
    ]
    r3 = run_config("inkling_cpu_share_095", inkling_args, long_ctx_target=8192)
    report["configs"]["inkling_cpu_share_095"] = r3
    save()

    # 4. nemochonk_cpu_share_095
    nemo_common = [
        "-m", "/home/ubuntu/ai/models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-Abliterated-UD-Q2_K_XL.gguf",
        "--mmproj", "/home/ubuntu/ai/models/nemochonk-nano-95b-a7b/mmproj-F16.gguf",
        "--no-mmproj-offload",
        *common_host,
        "-ngl", "99", "--cpu-moe",
        "--fit", "on", "--fit-target", "256",
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1", "-c", "8192", "-t", "4", "--jinja",
    ]
    r4 = run_config(
        "nemochonk_cpu_share_095",
        nemo_common + ["--moe-cache-mib", "2400", "--moe-cache-cpu-share", "0.95"],
        long_ctx_target=6800,
    )
    report["configs"]["nemochonk_cpu_share_095"] = r4
    save()

    # 5. nemochonk_mtp_cpumoe
    r5 = run_config(
        "nemochonk_mtp_cpumoe",
        nemo_common + [
            "--spec-type", "draft-mtp",
            "-md", "/home/ubuntu/ai/models/nemochonk-nano-95b-a7b/mtp.gguf",
        ],
        long_ctx_target=6800,
    )
    report["configs"]["nemochonk_mtp_cpumoe"] = r5
    save()

    # 6. nemochonk_mtp_cache
    r6 = run_config(
        "nemochonk_mtp_cache",
        nemo_common + [
            "--moe-cache-mib", "800", "--moe-cache-cpu-share", "0.95",
            "--spec-type", "draft-mtp",
            "-md", "/home/ubuntu/ai/models/nemochonk-nano-95b-a7b/mtp.gguf",
        ],
        long_ctx_target=6800,
    )
    report["configs"]["nemochonk_mtp_cache"] = r6
    save()

    print(f"\nSaved bonus tuning report to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
