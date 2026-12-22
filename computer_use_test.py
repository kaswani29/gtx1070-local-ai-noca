#!/usr/bin/env python3
"""Read-only Mac mini screen-understanding & click-grounding helper using ubuntu-gpu (GTX 1070)."""
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BASE_URL = "http://ubuntu-gpu.local:8080/v1"


def capture_downscaled_png(max_width: int = 1280) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        raw_png = Path(td) / "screen.png"
        scaled_png = Path(td) / "scaled.png"
        subprocess.run(["screencapture", "-x", str(raw_png)], check=True)
        subprocess.run(
            ["sips", "-Z", str(max_width), str(raw_png), "--out", str(scaled_png)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return scaled_png.read_bytes()


def ask_screen(task: str, model: str = "vision"):
    png_bytes = capture_downscaled_png(1280)
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": model,
        "reasoning_effort": "low",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a macOS GUI computer-use assistant. "
                            "Given this screenshot and task, respond with JSON: "
                            '{"thought": "...", "action": "click|type|done", "x": 0-1000, "y": 0-1000, "text": "optional"}.\n'
                            f"Task: {task}"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 200,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    print(f"Model: {model} | Elapsed: {dt:.2f}s | PNG: {len(png_bytes)//1024} KB")
    print(res["choices"][0]["message"]["content"])


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Describe the active window and give click coordinates for its main button or search bar."
    ask_screen(task, model="vision")
