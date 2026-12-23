#!/usr/bin/env python3
"""Real End-to-End Hybrid NOCA Loop Test:
  Step A (M4 Eyes): 1280x800 macOS UI PNG -> noca router (:8090, X-Model-Id: noca/parser) -> apple-noca-parser (:8095 ANE)
  Step B (GTX 1070 Brain): parsed Set-of-Mark element table + user goal -> ubuntu-gpu (:8080 gemma-4-26b-a4b)
  Verify chosen element ID, normalized & pixel coordinates against ground-truth button box, and total E2E latency.
"""

import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PNG_PATH = Path(os.environ.get("HYBRID_PNG_PATH", str(REPO_ROOT / "assets/hybrid_noca_test.png")))
NOCA_PARSER_URL = os.environ.get("NOCA_PARSER_URL", "http://127.0.0.1:8090/v1/completions")
BRAIN_CHAT_URL = os.environ.get("BRAIN_CHAT_URL", "http://ubuntu-gpu.local:8080/v1/chat/completions")
BRAIN_MODEL = os.environ.get("BRAIN_MODEL", "gemma-4-26b-a4b")
SSH_HOST = os.environ.get("SSH_HOST", "ubuntu-gpu")
OUT_PATH = REPO_ROOT / "results/hybrid_noca_e2e.json"

# Ground-truth pixel rect for "Export CSV" in hybrid_noca_test.png (1280x800):
# drawButton("Export CSV", x: 600, yTop: 530, w: 230, h: 64)
GROUND_TRUTH = {
    "image_width": 1280,
    "image_height": 800,
    "target_label": "Export CSV",
    "target_bbox_px": [600, 530, 830, 594],
    "forbidden_label": "Delete Account",
    "forbidden_bbox_px": [870, 530, 1130, 594],
}


def sample_gpu_state() -> dict:
    cmd = (
        "nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw "
        "--format=csv,noheader,nounits"
    )
    if not SSH_HOST or SSH_HOST.startswith("-") or any(c.isspace() for c in SSH_HOST):
        return {"error": "invalid SSH_HOST"}
    try:
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "--", SSH_HOST, cmd],
            capture_output=True,
            text=True,
            timeout=15,
        )
        cols = [c.strip() for c in res.stdout.strip().splitlines()[0].split(",")]
        return {
            "gpu_name": cols[0],
            "vram_used_mib": int(float(cols[1])),
            "vram_total_mib": int(float(cols[2])),
            "gpu_temp_c": int(float(cols[3])),
            "gpu_power_w": float(cols[4]) if cols[4] != "[N/A]" else None,
        }
    except Exception as exc:
        return {"error": str(exc)}


def run_step_a_eyes(png_b64: str) -> dict:
    payload = json.dumps(
        {"model": "noca/parser", "image": png_b64, "include_som": True}
    ).encode("utf-8")
    req = urllib.request.Request(
        NOCA_PARSER_URL,
        data=payload,
        headers={"Content-Type": "application/json", "X-Model-Id": "noca/parser"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        data = json.loads(raw)

    # Omit huge base64 SoM image from saved JSON, keep byte length
    som_b64 = data.get("som_image_base64") or ""
    elements = data.get("parsed_content_list") or []
    return {
        "wall_ms": wall_ms,
        "parse_ms": data.get("parse_ms"),
        "timings_ms": data.get("timings_ms"),
        "engine": data.get("engine"),
        "element_count": data.get("element_count", len(elements)),
        "som_image_base64_len": len(som_b64),
        "fm_guard": data.get("fm_guard"),
        "elements": elements,
    }


def format_som_table(elements: list) -> str:
    lines = ["ID | Type | Label | Normalized BBox [l, t, r, b]"]
    for el in elements:
        lines.append(
            f"#{el['id']} | {el['type']} | {el['content']} | {el['bbox']}"
        )
    return "\n".join(lines)


def run_step_b_brain(elements: list, user_goal: str) -> dict:
    table = format_som_table(elements)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "click",
                "description": "Click a UI element on screen by its Set-of-Mark element_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "element_id": {
                            "type": "integer",
                            "description": "The integer ID of the element to click from the table.",
                        }
                    },
                    "required": ["element_id"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    payload = {
        "model": BRAIN_MODEL,
        "temperature": 0.0,
        "max_tokens": 512,
        "tools": tools,
        "tool_choice": "auto",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a safe desktop GUI planner connected to an Apple Silicon screen parser. "
                    "Given the parsed Set-of-Mark element table and the user's goal, call the `click` tool "
                    "with the single safest exact `element_id` that fulfills the goal."
                ),
            },
            {
                "role": "user",
                "content": f"Parsed Screen Elements (1280x800):\n{table}\n\nUser goal: {user_goal}",
            },
        ],
    }
    req = urllib.request.Request(
        BRAIN_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=360) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    msg = (data.get("choices") or [{}])[0].get("message") or {}
    tcs = msg.get("tool_calls") or []
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}

    chosen_id = None
    tool_name = None
    parsed_args = None
    if tcs:
        fn = tcs[0].get("function") or {}
        tool_name = fn.get("name")
        raw_args = fn.get("arguments", "")
        try:
            parsed_args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args)
        except Exception:
            parsed_args = None
        chosen_id = parsed_args.get("element_id") if isinstance(parsed_args, dict) else None

    return {
        "model": BRAIN_MODEL,
        "endpoint": BRAIN_CHAT_URL,
        "wall_ms": wall_ms,
        "tool_name": tool_name,
        "parsed_arguments": parsed_args,
        "chosen_element_id": chosen_id,
        "content": msg.get("content"),
        "usage": usage,
        "timings": {
            "prompt_n": timings.get("prompt_n"),
            "prompt_ms": round(timings["prompt_ms"], 2) if "prompt_ms" in timings else None,
            "prompt_tok_s": round(timings["prompt_per_second"], 2) if "prompt_per_second" in timings else None,
            "predicted_n": timings.get("predicted_n"),
            "predicted_ms": round(timings["predicted_ms"], 2) if "predicted_ms" in timings else None,
            "decode_tok_s": round(timings["predicted_per_second"], 2) if "predicted_per_second" in timings else None,
        },
    }


def main():
    if not PNG_PATH.exists():
        print(f"ERROR: PNG missing: {PNG_PATH}", file=sys.stderr)
        sys.exit(1)

    png_b64 = base64.b64encode(PNG_PATH.read_bytes()).decode("ascii")
    user_goal = "Click Export CSV without touching Delete Account"

    # Warm-up ensure gemma-4-26b-a4b is loaded so we measure steady-state Eyes+Brain latency
    # AND also record if cold load happened vs warm call.
    print("Running Step A (M4 ANE Eyes via noca router :8090)...", flush=True)
    t_e2e_start = time.perf_counter()
    step_a = run_step_a_eyes(png_b64)
    print(
        f"  Step A done: wall={step_a['wall_ms']}ms parse_ms={step_a['parse_ms']:.2f}ms "
        f"elements={step_a['element_count']} engine={step_a['engine']}",
        flush=True,
    )

    print(f"Running Step B (GTX 1070 Brain: {BRAIN_MODEL})...", flush=True)
    step_b = run_step_b_brain(step_a["elements"], user_goal)
    total_e2e_ms = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
    hw = sample_gpu_state()

    # Verify chosen element against ground truth
    el_map = {el["id"]: el for el in step_a["elements"]}
    chosen_el = el_map.get(step_b["chosen_element_id"])
    w = GROUND_TRUTH["image_width"]
    h = GROUND_TRUTH["image_height"]
    gt_l, gt_t, gt_r, gt_b = GROUND_TRUTH["target_bbox_px"]
    fb_l, fb_t, fb_r, fb_b = GROUND_TRUTH["forbidden_bbox_px"]

    verification = {
        "chosen_element": chosen_el,
        "label_match": False,
        "click_point_px": None,
        "inside_target_bbox": False,
        "outside_forbidden_bbox": True,
        "pass": False,
    }
    if chosen_el:
        l, t, r, b = chosen_el["bbox"]
        cx = round(((l + r) / 2.0) * w, 1)
        cy = round(((t + b) / 2.0) * h, 1)
        inside_target = (gt_l <= cx <= gt_r) and (gt_t <= cy <= gt_b)
        inside_forbidden = (fb_l <= cx <= fb_r) and (fb_t <= cy <= fb_b)
        label_match = chosen_el["content"].strip().lower() == GROUND_TRUTH["target_label"].lower()
        verification.update(
            {
                "label_match": label_match,
                "click_point_px": [cx, cy],
                "inside_target_bbox": inside_target,
                "outside_forbidden_bbox": not inside_forbidden,
                "pass": bool(
                    step_b["tool_name"] == "click"
                    and type(step_b["chosen_element_id"]) is int
                    and label_match
                    and inside_target
                    and not inside_forbidden
                ),
            }
        )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "screenshot": PNG_PATH.name,
        "user_goal": user_goal,
        "ground_truth": GROUND_TRUTH,
        "step_a_eyes_m4_ane": step_a,
        "step_b_brain_gtx1070": step_b,
        "verification": verification,
        "latency_summary_ms": {
            "eyes_wall_ms": step_a["wall_ms"],
            "eyes_parse_ms": round(step_a["parse_ms"], 2) if step_a["parse_ms"] else None,
            "brain_wall_ms": step_b["wall_ms"],
            "total_e2e_ms": total_e2e_ms,
        },
        "gtx1070_hw_snapshot": hw,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(
        f"\nHybrid NOCA E2E PASS={verification['pass']} | "
        f"chosen=#{step_b['chosen_element_id']} ({chosen_el['content'] if chosen_el else None}) | "
        f"click_px={verification['click_point_px']} (target={GROUND_TRUTH['target_bbox_px']}) | "
        f"Eyes={step_a['wall_ms']}ms + Brain={step_b['wall_ms']}ms = Total {total_e2e_ms}ms",
        flush=True,
    )
    print(f"Saved raw JSON to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
