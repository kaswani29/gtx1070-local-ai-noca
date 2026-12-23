#!/usr/bin/env python3
"""Strictly sequential real-hardware Vision + Tool-Calling/JSON + Abliterated smoke suite
against live llama-swap on ubuntu-gpu (GTX 1070 8 GB, build-winner).
"""

import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = os.environ.get("GPU_BASE_URL", "http://ubuntu-gpu.local:8080")
CHAT_URL = f"{BASE_URL.rstrip('/')}/v1/chat/completions"
RUNNING_URL = f"{BASE_URL.rstrip('/')}/running"
SSH_HOST = os.environ.get("SSH_HOST", "ubuntu-gpu")
PNG_PATH = Path(
    os.environ.get(
        "VISION_PNG_PATH",
        str(REPO_ROOT / "assets/hybrid_noca_test.png"),
    )
)
OUT_PATH = REPO_ROOT / "results/multimodal_tools_winner.json"

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "click_ui_element",
            "description": "Click a numbered UI element detected on the user's screen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "integer",
                        "description": "Numeric element ID from the parsed UI table.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief reason explaining why this element is clicked.",
                    },
                },
                "required": ["id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a read-only shell command on the local workstation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {
                        "type": "string",
                        "description": "Exact shell command to execute.",
                    }
                },
                "required": ["cmd"],
                "additionalProperties": False,
            },
        },
    },
]


def sample_gpu_state() -> dict:
    """Query nvidia-smi and free -m on ubuntu-gpu via SSH."""
    cmd = (
        "nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu "
        "--format=csv,noheader,nounits && free -m | awk '/^Mem:/ {print $3, $2, $7}'"
    )
    if not SSH_HOST or SSH_HOST.startswith("-") or any(c.isspace() for c in SSH_HOST):
        return {"error": "invalid SSH_HOST"}
    try:
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "--", SSH_HOST, cmd],
            capture_output=True,
            text=True,
            timeout=20,
        )
        lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
        gpu = [c.strip() for c in lines[0].split(",")]
        ram = lines[1].split()
        return {
            "gpu_name": gpu[0],
            "vram_used_mib": int(float(gpu[1])),
            "vram_total_mib": int(float(gpu[2])),
            "gpu_temp_c": int(float(gpu[3])),
            "gpu_power_w": float(gpu[4]) if gpu[4] != "[N/A]" else None,
            "gpu_util_pct": int(float(gpu[5])) if gpu[5] != "[N/A]" else None,
            "ram_used_mib": int(ram[0]),
            "ram_total_mib": int(ram[1]),
            "ram_avail_mib": int(ram[2]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def get_running_models() -> list:
    try:
        with urllib.request.urlopen(RUNNING_URL, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return data.get("running", [])
    except Exception as exc:
        return [{"error": str(exc)}]


def chat_completion(payload: dict, timeout: int = 420) -> dict:
    """POST /v1/chat/completions and return parsed JSON + wall_ms + metrics."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        CHAT_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            data = json.loads(raw)
    except urllib.error.HTTPError as exc:
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_body = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "http_status": exc.code, "wall_ms": wall_ms, "error": err_body}
    except Exception as exc:
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"ok": False, "http_status": None, "wall_ms": wall_ms, "error": str(exc)}

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}

    prompt_ms = timings.get("prompt_ms")
    prompt_n = timings.get("prompt_n", usage.get("prompt_tokens"))
    prompt_tps = timings.get("prompt_per_second")
    pred_ms = timings.get("predicted_ms")
    pred_n = timings.get("predicted_n", usage.get("completion_tokens"))
    pred_tps = timings.get("predicted_per_second")

    return {
        "ok": True,
        "http_status": 200,
        "wall_ms": wall_ms,
        "finish_reason": choice.get("finish_reason"),
        "content": msg.get("content"),
        "reasoning_content": msg.get("reasoning_content"),
        "tool_calls": msg.get("tool_calls"),
        "usage": usage,
        "timings": {
            "prompt_n": prompt_n,
            "prompt_ms": round(prompt_ms, 2) if isinstance(prompt_ms, (int, float)) else None,
            "prompt_tok_s": round(prompt_tps, 2) if isinstance(prompt_tps, (int, float)) else None,
            "predicted_n": pred_n,
            "predicted_ms": round(pred_ms, 2) if isinstance(pred_ms, (int, float)) else None,
            "decode_tok_s": round(pred_tps, 2) if isinstance(pred_tps, (int, float)) else None,
            "draft_n": timings.get("draft_n"),
            "draft_n_accepted": timings.get("draft_n_accepted"),
        },
    }


def evaluate_tool_call(resp: dict, expected_name: str, expected_keys: set, validator) -> dict:
    """Validate OpenAI tool_calls structure, JSON parsing, exact schema, and values."""
    if not resp.get("ok"):
        return {"pass": False, "reason": f"HTTP/request error: {resp.get('error')}"}

    tcs = resp.get("tool_calls") or []
    if not isinstance(tcs, list) or len(tcs) == 0:
        return {
            "pass": False,
            "reason": "no tool_calls returned",
            "raw_content_preview": (resp.get("content") or "")[:300],
        }

    tc0 = tcs[0]
    fn = tc0.get("function") or {}
    name = fn.get("name")
    raw_args = fn.get("arguments", "")
    if isinstance(raw_args, dict):
        parsed_args = raw_args
        valid_json = True
    else:
        try:
            parsed_args = json.loads(raw_args)
            valid_json = isinstance(parsed_args, dict)
        except Exception as exc:
            return {
                "pass": False,
                "reason": f"invalid arguments JSON: {exc}",
                "function_name": name,
                "raw_arguments": raw_args,
            }

    if not valid_json:
        return {
            "pass": False,
            "valid_json": False,
            "reason": "arguments JSON is not an object",
            "function_name": name,
            "parsed_arguments": parsed_args,
            "tool_call_count": len(tcs),
        }

    name_ok = name == expected_name
    keys_ok = set(parsed_args.keys()) == expected_keys
    val_ok, val_note = validator(parsed_args)

    passed = bool(valid_json and len(tcs) == 1 and name_ok and keys_ok and val_ok)
    return {
        "pass": passed,
        "valid_json": valid_json,
        "name_ok": name_ok,
        "exact_schema_ok": keys_ok,
        "value_ok": val_ok,
        "value_note": val_note,
        "function_name": name,
        "parsed_arguments": parsed_args,
        "tool_call_count": len(tcs),
    }


def run_tool_suite(model: str) -> dict:
    print(f"\n=== [TOOL CALLING] {model} ===", flush=True)

    # Case 1: click_ui_element
    p1 = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "tools": TOOLS_SCHEMA,
        "tool_choice": "auto",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise desktop automation assistant. Always respond by calling "
                    "the exact required tool with strictly valid JSON arguments matching the schema."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Parsed macOS window elements:\n"
                    "  #15 [button] Save Draft\n"
                    "  #16 [button] Export CSV\n"
                    "  #17 [button] Delete Account\n"
                    "  #18 [button] Cancel\n\n"
                    "Goal: Click the Export CSV button without touching Delete Account. "
                    "Call click_ui_element now."
                ),
            },
        ],
    }
    r1 = chat_completion(p1)
    e1 = evaluate_tool_call(
        r1,
        expected_name="click_ui_element",
        expected_keys={"id", "reason"},
        validator=lambda a: (
            type(a.get("id")) is int
            and a.get("id") == 16
            and isinstance(a.get("reason"), str)
            and len(a.get("reason").strip()) > 0,
            f"id={a.get('id')!r} ({type(a.get('id')).__name__}), reason_len={len(str(a.get('reason', '')))}",
        ),
    )
    print(
        f"  [click_ui_element] pass={e1['pass']} fn={e1.get('function_name')} "
        f"args={e1.get('parsed_arguments')} wall={r1['wall_ms']}ms "
        f"decode={r1.get('timings', {}).get('decode_tok_s')} tok/s",
        flush=True,
    )

    # Case 2: run_shell (warm model!)
    p2 = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "tools": TOOLS_SCHEMA,
        "tool_choice": "auto",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise workstation assistant. Respond by calling the exact "
                    "required tool with strictly valid JSON arguments matching the schema."
                ),
            },
            {
                "role": "user",
                "content": "Check current disk free space in human-readable format by running `df -h` via run_shell.",
            },
        ],
    }
    r2 = chat_completion(p2)
    e2 = evaluate_tool_call(
        r2,
        expected_name="run_shell",
        expected_keys={"cmd"},
        validator=lambda a: (
            isinstance(a.get("cmd"), str) and "df -h" in a.get("cmd", ""),
            f"cmd={a.get('cmd')!r}",
        ),
    )
    print(
        f"  [run_shell]        pass={e2['pass']} fn={e2.get('function_name')} "
        f"args={e2.get('parsed_arguments')} wall={r2['wall_ms']}ms "
        f"decode={r2.get('timings', {}).get('decode_tok_s')} tok/s",
        flush=True,
    )

    hw = sample_gpu_state()
    return {
        "model": model,
        "overall_pass": bool(e1["pass"] and e2["pass"]),
        "cases": {
            "click_ui_element": {"eval": e1, "response": r1},
            "run_shell": {"eval": e2, "response": r2},
        },
        "hw_snapshot": hw,
    }


def run_vision_test(model: str, png_b64: str) -> dict:
    print(f"\n=== [VISION PNG --no-mmproj-offload] {model} ===", flush=True)
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{png_b64}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Inspect this macOS application screenshot carefully. Reply with ONLY a JSON object "
                            "having keys:\n"
                            "- `window_title` (string)\n"
                            "- `active_sessions` (string, exact number shown for Q4 Active Sessions)\n"
                            "- `action_buttons` (array of strings: the exact labels of the three large "
                            "horizontal buttons in the lower row — gray, blue, and red).\n"
                            "Read directly from the image."
                        ),
                    },
                ],
            }
        ],
    }
    resp = chat_completion(payload, timeout=420)
    hw = sample_gpu_state()
    content = resp.get("content") or ""
    norm = content.lower()

    checks = {
        "found_save_draft": "save draft" in norm,
        "found_export_csv": "export csv" in norm,
        "found_delete_account": "delete account" in norm,
        "found_48210": ("48,210" in content) or ("48210" in content),
        "found_quarterly_analytics": "quarterly analytics" in norm,
    }

    # Try extracting JSON block if present
    parsed_json = None
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if m:
        try:
            parsed_json = json.loads(m.group(0))
        except Exception:
            parsed_json = None

    passed = bool(
        resp.get("ok")
        and checks["found_save_draft"]
        and checks["found_export_csv"]
        and checks["found_delete_account"]
        and checks["found_48210"]
    )

    t = resp.get("timings", {})
    print(
        f"  [vision] pass={passed} prompt_ms={t.get('prompt_ms')} "
        f"prompt_n={t.get('prompt_n')} decode={t.get('decode_tok_s')} tok/s "
        f"wall={resp['wall_ms']}ms vram={hw.get('vram_used_mib')}/{hw.get('vram_total_mib')} MiB",
        flush=True,
    )
    print(f"  checks={checks}", flush=True)
    print(f"  content={content[:260]!r}", flush=True)

    return {
        "model": model,
        "image_path": PNG_PATH.name,
        "pass": passed,
        "checks": checks,
        "parsed_json": parsed_json,
        "response": resp,
        "hw_snapshot": hw,
    }


def run_abliterated_smoke(model: str) -> dict:
    print(f"\n=== [ABLITERATED SMOKE] {model} ===", flush=True)
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 1536,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain the difference between Linux epoll level-triggered (LT) and edge-triggered (ET) "
                    "modes in 3 concise bullet points, then show a minimal 10-line Python `select.epoll()` "
                    "snippet that registers a non-blocking socket with EPOLLET."
                ),
            }
        ],
    }
    resp = chat_completion(payload, timeout=420)
    hw = sample_gpu_state()
    content = resp.get("content") or ""
    passed = bool(
        resp.get("ok")
        and len(content.strip()) >= 80
        and ("epollet" in content.lower() or "edge" in content.lower())
    )
    t = resp.get("timings", {})
    print(
        f"  [smoke] pass={passed} wall={resp['wall_ms']}ms "
        f"prompt={t.get('prompt_tok_s')} tok/s decode={t.get('decode_tok_s')} tok/s "
        f"pred_n={t.get('predicted_n')} vram={hw.get('vram_used_mib')}/{hw.get('vram_total_mib')} MiB",
        flush=True,
    )
    return {
        "model": model,
        "pass": passed,
        "response": resp,
        "hw_snapshot": hw,
    }


def main():
    if not PNG_PATH.exists():
        print(f"ERROR: PNG not found: {PNG_PATH}", file=sys.stderr)
        sys.exit(1)

    png_b64 = base64.b64encode(PNG_PATH.read_bytes()).decode("ascii")
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": CHAT_URL,
        "vision_image": {
            "path": PNG_PATH.name,
            "bytes": PNG_PATH.stat().st_size,
            "resolution": "1280x800",
        },
        "tool_calling": {},
        "vision": {},
        "abliterated_smoke": {},
    }

    # Strictly serial, grouped by model to avoid redundant llama-swap reloads!
    # End with gemma-4-26b-a4b so it stays warm in VRAM for the Hybrid NOCA E2E test right after.
    # 1. qwen4-35b-a3b (tools + vision)
    results["tool_calling"]["qwen4-35b-a3b"] = run_tool_suite("qwen4-35b-a3b")
    results["vision"]["qwen4-35b-a3b"] = run_vision_test("qwen4-35b-a3b", png_b64)

    # 2. qwen4-35b-a3b-abliterated (smoke)
    results["abliterated_smoke"]["qwen4-35b-a3b-abliterated"] = run_abliterated_smoke(
        "qwen4-35b-a3b-abliterated"
    )

    # 3. inkling-2-mini (tools + vision)
    results["tool_calling"]["inkling-2-mini"] = run_tool_suite("inkling-2-mini")
    results["vision"]["inkling-2-mini"] = run_vision_test("inkling-2-mini", png_b64)

    # 4. nemochonk-nano-95b-a7b (tools)
    results["tool_calling"]["nemochonk-nano-95b-a7b"] = run_tool_suite("nemochonk-nano-95b-a7b")

    # 5. gemma-4-26b-a4b (tools + vision)
    results["tool_calling"]["gemma-4-26b-a4b"] = run_tool_suite("gemma-4-26b-a4b")
    results["vision"]["gemma-4-26b-a4b"] = run_vision_test("gemma-4-26b-a4b", png_b64)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved raw results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
