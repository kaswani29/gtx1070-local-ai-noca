#!/usr/bin/env python3
"""
Benchmark Progression Tracker & Publication-Grade Chart Generator.

Reads raw benchmark JSON files from `/Users/macmini/local_model/results/`
(baseline_*.json, optimized_all5.json, plus any --extra-results JSON files)
together with the editable `optimization_history.json` ledger, and generates
crisp SVG + 2x Retina PNG charts suitable for GitHub READMEs and r/LocalLLaMA:

  1. chart1_baseline_vs_optimized.{svg,png}
  2. chart2_optimization_waterfall.{svg,png}
  3. chart3_vram_efficiency.{svg,png}

Zero external Python dependencies required (pure Python stdlib SVG builder).
PNG conversion auto-detects: cairosvg -> rsvg-convert -> inkscape -> macOS Swift WKWebView.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Inter, Helvetica, Arial, sans-serif"
FONT_MONO = "'SF Mono', ui-monospace, Menlo, Monaco, Consolas, 'Liberation Mono', monospace"

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0D1117",
        "panel": "#161B22",
        "panel_alt": "#1C2128",
        "border": "#30363D",
        "grid": "#262C36",
        "grid_strong": "#38414E",
        "text": "#F0F6FC",
        "text_secondary": "#B1BAC4",
        "text_muted": "#8B949E",
        "baseline_top": "#64748B",
        "baseline_bot": "#475569",
        "baseline_stroke": "#94A3B8",
        "opt_top": "#22D3EE",
        "opt_bot": "#10B981",
        "best_top": "#34D399",
        "best_bot": "#059669",
        "step_top": "#38BDF8",
        "step_bot": "#0284C7",
        "ref_color": "#F59E0B",
        "ref_bg": "#2B210B",
        "ref_border": "#B45309",
        "trap_top": "#FB7185",
        "trap_bot": "#E11D48",
        "trap_bg": "#33111A",
        "trap_border": "#F43F5E",
        "badge_green_bg": "#0F2E24",
        "badge_green_border": "#10B981",
        "badge_green_text": "#34D399",
        "badge_cyan_bg": "#0C2938",
        "badge_cyan_border": "#06B6D4",
        "badge_cyan_text": "#67E8F9",
        "pill_bg": "#21262D",
        "pill_border": "#30363D",
        "zone_sweet": "#10B981",
        "zone_read": "#38BDF8",
        "vram_track": "#21262D",
        "vram_base": "#475569",
        "vram_added": "#14B8A6",
        "arch_moe": "#22D3EE",
        "arch_moe_big": "#A78BFA",
        "arch_looped": "#FB923C",
        "arch_dense": "#F472B6",
        "arch_gemma": "#34D399",
        "bubble_text": "#0B1117",
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F6F8FA",
        "panel_alt": "#EEF2F6",
        "border": "#D0D7DE",
        "grid": "#E5EAF0",
        "grid_strong": "#CBD5E1",
        "text": "#1F2328",
        "text_secondary": "#424A53",
        "text_muted": "#656D76",
        "baseline_top": "#94A3B8",
        "baseline_bot": "#64748B",
        "baseline_stroke": "#475569",
        "opt_top": "#0891B2",
        "opt_bot": "#059669",
        "best_top": "#10B981",
        "best_bot": "#047857",
        "step_top": "#0284C7",
        "step_bot": "#0369A1",
        "ref_color": "#D97706",
        "ref_bg": "#FEF3C7",
        "ref_border": "#D97706",
        "trap_top": "#F43F5E",
        "trap_bot": "#BE123C",
        "trap_bg": "#FFE4E6",
        "trap_border": "#E11D48",
        "badge_green_bg": "#DCFCE7",
        "badge_green_border": "#16A34A",
        "badge_green_text": "#15803D",
        "badge_cyan_bg": "#E0F2FE",
        "badge_cyan_border": "#0284C7",
        "badge_cyan_text": "#0369A1",
        "pill_bg": "#EAEFF4",
        "pill_border": "#D0D7DE",
        "zone_sweet": "#10B981",
        "zone_read": "#0284C7",
        "vram_track": "#E2E8F0",
        "vram_base": "#64748B",
        "vram_added": "#0D9488",
        "arch_moe": "#0891B2",
        "arch_moe_big": "#7C3AED",
        "arch_looped": "#EA580C",
        "arch_dense": "#DB2777",
        "arch_gemma": "#059669",
        "bubble_text": "#FFFFFF",
    },
}


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def load_and_merge_data(
    history_path: Path,
    results_dir: Path | None,
    extra_results: list[Path],
) -> dict[str, Any]:
    """Load optimization_history.json and merge live metrics from results/*.json."""
    with history_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    models_by_id = {m["id"]: m for m in data["models"]}
    loaded_files: list[str] = []

    def apply_result_file(path: Path) -> None:
        if not path.is_file():
            return
        try:
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            print(f"[warn] Could not read {path}: {exc}", file=sys.stderr)
            return

        results = payload.get("results")
        if not isinstance(results, dict):
            return
        label = str(payload.get("label", "")).lower()
        is_baseline = label == "baseline" or path.name.startswith("baseline_")
        loaded_files.append(path.name)

        for model_id, entry in results.items():
            if model_id not in models_by_id or not isinstance(entry, dict):
                continue
            m = models_by_id[model_id]
            med = entry.get("median_tok_per_s")
            mem = entry.get("memory") if isinstance(entry.get("memory"), dict) else {}
            vram = mem.get("vram_used_mib")
            power = mem.get("gpu_power_w")

            if is_baseline:
                if isinstance(med, (int, float)):
                    m["baseline_tok_s"] = round(float(med), 2)
                if isinstance(vram, (int, float)):
                    m["baseline_vram_mib"] = int(vram)
                if isinstance(power, (int, float)) and not m.get("gpu_power_w"):
                    m["gpu_power_w"] = round(float(power), 2)
                if isinstance(entry.get("median_ttft_s"), (int, float)):
                    m["baseline_ttft_s"] = round(float(entry["median_ttft_s"]), 3)
            else:
                if isinstance(med, (int, float)):
                    # Keep the newer/higher result from optimized/extra runs
                    m["optimized_tok_s"] = round(float(med), 2)
                if isinstance(vram, (int, float)):
                    m["optimized_vram_mib"] = int(vram)
                if isinstance(power, (int, float)):
                    m["gpu_power_w"] = round(float(power), 2)
                if isinstance(entry.get("median_ttft_s"), (int, float)):
                    m["optimized_ttft_s"] = round(float(entry["median_ttft_s"]), 3)
                warm_runs = entry.get("warm_runs") or []
                for wr in warm_runs:
                    if isinstance(wr, dict) and isinstance(wr.get("draft_accept_pct"), (int, float)):
                        m["draft_accept_pct"] = round(float(wr["draft_accept_pct"]), 1)
                        break

    if results_dir and results_dir.is_dir():
        # Apply baselines first, then optimized_all5.json
        for p in sorted(results_dir.glob("baseline_*.json")):
            apply_result_file(p)
        opt_all = results_dir / "optimized_all5.json"
        if opt_all.is_file():
            apply_result_file(opt_all)

    for extra in extra_results:
        apply_result_file(extra)

    # Sync any appended higher step from optimization_history.json (unless explicitly marked is_peak only)
    for m in data["models"]:
        steps = m.get("steps", [])
        best_non_peak = None
        for st in steps:
            if st.get("kind") in ("best", "deployed", "step"):
                val = float(st["tok_s"])
                if not st.get("is_peak") and (best_non_peak is None or val > best_non_peak):
                    best_non_peak = val
        # If user manually appended a higher step to optimization_history.json (e.g. Track 4),
        # honor it unless it's specifically Inkling's peak (18.77 vs deployed 17.95).
        if best_non_peak is not None and best_non_peak > m["optimized_tok_s"]:
            if m.get("peak_tok_s") and abs(best_non_peak - float(m["peak_tok_s"])) < 0.01:
                pass
            else:
                m["optimized_tok_s"] = round(best_non_peak, 2)

        base = float(m["baseline_tok_s"])
        opt = float(m["optimized_tok_s"])
        m["speedup_pct"] = ((opt - base) / base * 100.0) if base > 0 else 0.0
        m["speedup_x"] = (opt / base) if base > 0 else 1.0

    data["_loaded_result_files"] = loaded_files
    return data


def nice_ceil(val: float, step: float = 5.0) -> float:
    return math.ceil(val / step) * step


def svg_header(width: int, height: int, theme: dict[str, str], defs_extra: str = "") -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <defs>
    <linearGradient id="gradBaseline" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{theme['baseline_top']}"/>
      <stop offset="100%" stop-color="{theme['baseline_bot']}"/>
    </linearGradient>
    <linearGradient id="gradOptimized" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{theme['opt_top']}"/>
      <stop offset="100%" stop-color="{theme['opt_bot']}"/>
    </linearGradient>
    <linearGradient id="gradBest" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{theme['best_top']}"/>
      <stop offset="100%" stop-color="{theme['best_bot']}"/>
    </linearGradient>
    <linearGradient id="gradStep" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{theme['step_top']}"/>
      <stop offset="100%" stop-color="{theme['step_bot']}"/>
    </linearGradient>
    <linearGradient id="gradTrap" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{theme['trap_top']}"/>
      <stop offset="100%" stop-color="{theme['trap_bot']}"/>
    </linearGradient>
    <linearGradient id="gradRef" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FBBF24"/>
      <stop offset="100%" stop-color="#D97706"/>
    </linearGradient>
    <linearGradient id="gradVramAdded" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{theme['opt_top']}"/>
      <stop offset="100%" stop-color="{theme['opt_bot']}"/>
    </linearGradient>
    <filter id="softGlow" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="4" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
    {defs_extra}
  </defs>
  <rect x="0.75" y="0.75" width="{width - 1.5}" height="{height - 1.5}" rx="18" fill="{theme['bg']}" stroke="{theme['border']}" stroke-width="1.5"/>
'''


def pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    bg: str,
    border: str,
    fg: str,
    font_size: float = 12,
    mono: bool = True,
    weight: int = 700,
) -> str:
    ff = FONT_MONO if mono else FONT_SANS
    r = h / 2.0
    cx = x + w / 2.0
    cy = y + h / 2.0 + font_size * 0.34
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:.1f}" '
        f'fill="{bg}" stroke="{border}" stroke-width="1.2"/>'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" fill="{fg}" '
        f'font-family="{ff}" font-size="{font_size}" font-weight="{weight}">{esc(text)}</text>'
    )


# ---------------------------------------------------------------------------
# CHART 1: Baseline vs. Optimized Grouped Bar Chart (+ Apple M4 Reference)
# ---------------------------------------------------------------------------
def build_chart1_baseline_vs_optimized(data: dict[str, Any], theme: dict[str, str]) -> tuple[str, int, int]:
    W, H = 1280, 720
    models = data["models"]

    parts: list[str] = [svg_header(W, H, theme)]

    # Header
    parts.append(
        f'<text x="48" y="54" fill="{theme["text"]}" font-family="{FONT_SANS}" '
        f'font-size="25" font-weight="800" letter-spacing="-0.4">'
        f'2016 GTX 1070 (8 GB) — Baseline vs. Optimized Decode Throughput</text>'
    )
    parts.append(
        f'<text x="48" y="80" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="13">'
        f'5 Multimodal Vision+Tool Models (26B–95B) · Ubuntu 24.04 Native llama.cpp build-winner (5c9cd37 sm_61) · 48 GB DDR4-2133 · Median of 3 Warm Runs</text>'
    )

    # Top-right Legend
    lx = 876
    ly = 34
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="358" height="42" rx="10" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>'
    )
    # Swatch 1: Baseline
    parts.append(f'<rect x="{lx + 14}" y="{ly + 14}" width="13" height="13" rx="3" fill="url(#gradBaseline)"/>')
    parts.append(
        f'<text x="{lx + 33}" y="{ly + 25}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12" font-weight="600">Baseline</text>'
    )
    # Swatch 2: Optimized
    parts.append(f'<rect x="{lx + 100}" y="{ly + 14}" width="13" height="13" rx="3" fill="url(#gradOptimized)"/>')
    parts.append(
        f'<text x="{lx + 119}" y="{ly + 25}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12" font-weight="600">Optimized</text>'
    )
    # Swatch 3: M4 Ref
    parts.append(
        f'<line x1="{lx + 202}" y1="{ly + 20.5}" x2="{lx + 224}" y2="{ly + 20.5}" '
        f'stroke="{theme["ref_color"]}" stroke-width="2.5" stroke-dasharray="5,3"/>'
    )
    parts.append(
        f'<text x="{lx + 232}" y="{ly + 25}" fill="{theme["ref_color"]}" font-family="{FONT_SANS}" font-size="12" font-weight="700">Apple M4 (24GB)</text>'
    )

    # Plot card
    px0, py0, px1, py1 = 88, 114, 1234, 542
    pw, ph = px1 - px0, py1 - py0
    parts.append(
        f'<rect x="{px0 - 40}" y="{py0 - 12}" width="{pw + 48}" height="{ph + 142}" rx="14" '
        f'fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>'
    )

    max_val = max(
        max(float(m["optimized_tok_s"]), float(m.get("peak_tok_s") or 0))
        for m in models
    )
    y_max = max(40.0, nice_ceil(max_val * 1.22, 5.0))
    tick_step = 5.0 if y_max <= 45 else 10.0

    def y_pos(v: float) -> float:
        return py1 - (v / y_max) * ph

    # Horizontal grid lines + Y labels
    tick = 0.0
    while tick <= y_max + 0.001:
        yy = y_pos(tick)
        stroke = theme["grid_strong"] if tick == 0 else theme["grid"]
        dash = "" if tick == 0 else ' stroke-dasharray="4,5"'
        parts.append(
            f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" '
            f'stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{px0 - 12}" y="{yy + 4.5:.1f}" text-anchor="end" fill="{theme["text_muted"]}" '
            f'font-family="{FONT_MONO}" font-size="12">{int(tick)}</text>'
        )
        tick += tick_step

    # Y-axis title
    parts.append(
        f'<text x="34" y="{(py0 + py1) / 2:.1f}" text-anchor="middle" fill="{theme["text_muted"]}" '
        f'font-family="{FONT_SANS}" font-size="12.5" font-weight="600" '
        f'transform="rotate(-90 34 {(py0 + py1) / 2:.1f})">Decode Speed (tokens / sec)</text>'
    )

    # Apple M4 Reference Line (11.96 tok/s on Qwen4)
    qwen_ref = next((m["reference"] for m in models if m.get("reference")), None)
    if qwen_ref:
        ref_val = float(qwen_ref["tok_s"])
        ry = y_pos(ref_val)
        parts.append(
            f'<line x1="{px0}" y1="{ry:.1f}" x2="{px1}" y2="{ry:.1f}" '
            f'stroke="{theme["ref_color"]}" stroke-width="2.2" stroke-dasharray="7,5" opacity="0.9"/>'
        )

    # Bars
    n = len(models)
    group_w = pw / n
    bar_w = 64.0
    bar_gap = 12.0

    for idx, m in enumerate(models):
        gx = px0 + idx * group_w + group_w / 2.0
        bx_base = gx - bar_gap / 2.0 - bar_w
        bx_opt = gx + bar_gap / 2.0

        base_v = float(m["baseline_tok_s"])
        opt_v = float(m["optimized_tok_s"])
        peak_v = float(m["peak_tok_s"]) if m.get("peak_tok_s") else None

        y_base = y_pos(base_v)
        h_base = py1 - y_base
        y_opt = y_pos(opt_v)
        h_opt = py1 - y_opt

        # Baseline bar
        parts.append(
            f'<rect x="{bx_base:.1f}" y="{y_base:.1f}" width="{bar_w:.1f}" height="{h_base:.1f}" '
            f'rx="6" fill="url(#gradBaseline)"/>'
        )
        # Square bottom corners slightly for crisp baseline anchoring
        if h_base > 8:
            parts.append(
                f'<rect x="{bx_base:.1f}" y="{py1 - 6:.1f}" width="{bar_w:.1f}" height="6" fill="{theme["baseline_bot"]}"/>'
            )

        # Optimized bar
        parts.append(
            f'<rect x="{bx_opt:.1f}" y="{y_opt:.1f}" width="{bar_w:.1f}" height="{h_opt:.1f}" '
            f'rx="6" fill="url(#gradOptimized)"/>'
        )
        if h_opt > 8:
            parts.append(
                f'<rect x="{bx_opt:.1f}" y="{py1 - 6:.1f}" width="{bar_w:.1f}" height="6" fill="{theme["opt_bot"]}"/>'
            )

        # Optional peak extension marker (Inkling 18.77 at 3800 MiB)
        top_ref_y = y_opt
        if peak_v and peak_v > opt_v:
            y_peak = y_pos(peak_v)
            h_peak = y_opt - y_peak
            parts.append(
                f'<rect x="{bx_opt:.1f}" y="{y_peak:.1f}" width="{bar_w:.1f}" height="{h_peak + 4:.1f}" '
                f'rx="4" fill="{theme["best_top"]}" fill-opacity="0.22" '
                f'stroke="{theme["best_top"]}" stroke-width="1.6" stroke-dasharray="4,3"/>'
            )
            parts.append(
                f'<text x="{bx_opt + bar_w / 2:.1f}" y="{y_peak - 7:.1f}" text-anchor="middle" '
                f'fill="{theme["best_top"]}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700">'
                f'{peak_v:.2f} peak</text>'
            )
            top_ref_y = y_peak - 14

        # Value labels above bars
        parts.append(
            f'<text x="{bx_base + bar_w / 2:.1f}" y="{y_base - 8:.1f}" text-anchor="middle" '
            f'fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700">'
            f'{base_v:.2f}</text>'
        )
        opt_label_y = (y_opt + 18) if (peak_v and peak_v > opt_v) else (y_opt - 8)
        opt_label_color = "#081C15" if (peak_v and peak_v > opt_v) else theme["text"]
        parts.append(
            f'<text x="{bx_opt + bar_w / 2:.1f}" y="{opt_label_y:.1f}" text-anchor="middle" '
            f'fill="{opt_label_color}" font-family="{FONT_MONO}" font-size="14" font-weight="800">'
            f'{opt_v:.2f}</text>'
        )

        # Floating Speedup Badge
        sp_pct = m["speedup_pct"]
        sp_x = m["speedup_x"]
        badge_txt = f"+{sp_pct:.1f}% ({sp_x:.2f}×)" if sp_x >= 1.95 else f"+{sp_pct:.1f}%"
        bw = 114 if sp_x >= 1.95 else 78
        bh = 24
        badge_y = min(y_base, top_ref_y) - 46
        badge_y = max(py0 + 2, badge_y)
        parts.append(
            pill(
                gx - bw / 2.0,
                badge_y,
                bw,
                bh,
                badge_txt,
                theme["badge_green_bg"],
                theme["badge_green_border"],
                theme["badge_green_text"],
                font_size=12,
                mono=True,
                weight=800,
            )
        )

        # Model X-axis labels
        parts.append(
            f'<text x="{gx:.1f}" y="{py1 + 26}" text-anchor="middle" fill="{theme["text"]}" '
            f'font-family="{FONT_SANS}" font-size="14.5" font-weight="700">{esc(m["short_name"])}</text>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{py1 + 46}" text-anchor="middle" fill="{theme["text_muted"]}" '
            f'font-family="{FONT_SANS}" font-size="11.8">{esc(m["arch_label"])} · {m["size_gb"]:.1f} GB</text>'
        )
        # Speculative / optimization method pill
        if m.get("draft_method") and m.get("draft_accept_pct"):
            method_short = m["draft_method"].replace("draft-", "").upper()
            meta_txt = f"{method_short} {m['draft_accept_pct']:.1f}% acc"
        else:
            meta_txt = "MoE Cache 2.4G"
        pw_pill = 128
        parts.append(
            pill(
                gx - pw_pill / 2.0,
                py1 + 58,
                pw_pill,
                22,
                meta_txt,
                theme["pill_bg"],
                theme["pill_border"],
                theme["text_secondary"],
                font_size=11,
                mono=True,
                weight=600,
            )
        )

        # Qwen4 Apple M4 callout marker on Qwen4 bar
        if m.get("reference"):
            ref_v = float(m["reference"]["tok_s"])
            ry = y_pos(ref_v)
            ratio = opt_v / ref_v
            # Highlight dot on the M4 line at Qwen4
            parts.append(
                f'<circle cx="{bx_opt + bar_w / 2:.1f}" cy="{ry:.1f}" r="5.5" '
                f'fill="{theme["ref_color"]}" stroke="{theme["bg"]}" stroke-width="2"/>'
            )
            # Callout box cleanly placed in the wide-open upper-right sky above NemoChonk & Muse-Glimmer
            box_w = 336
            box_h = 56
            box_x = px1 - box_w - 8
            box_y = py0 + 26
            parts.append(
                f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w}" height="{box_h}" rx="10" '
                f'fill="{theme["ref_bg"]}" stroke="{theme["ref_border"]}" stroke-width="1.4"/>'
            )
            parts.append(
                f'<text x="{box_x + 14:.1f}" y="{box_y + 22:.1f}" fill="{theme["ref_color"]}" '
                f'font-family="{FONT_SANS}" font-size="12.5" font-weight="800">'
                f'Apple M4 Mac mini (24 GB): {ref_v:.2f} tok/s</text>'
            )
            parts.append(
                f'<text x="{box_x + 14:.1f}" y="{box_y + 42:.1f}" fill="{theme["text_secondary"]}" '
                f'font-family="{FONT_SANS}" font-size="11.8" font-weight="600">'
                f'Qwen4 on GTX 1070 is {ratio:.2f}× faster ({opt_v:.2f} vs {ref_v:.2f})</text>'
            )
            # Vertical dashed pointer dropping cleanly from right side of callout box down to the M4 line
            ptr_x = px1 - 26
            parts.append(
                f'<line x1="{ptr_x:.1f}" y1="{box_y + box_h:.1f}" '
                f'x2="{ptr_x:.1f}" y2="{ry - 4:.1f}" '
                f'stroke="{theme["ref_color"]}" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.85"/>'
            )
            parts.append(
                f'<circle cx="{ptr_x:.1f}" cy="{ry:.1f}" r="4" fill="{theme["ref_color"]}"/>'
            )

    # Footer
    parts.append(
        f'<text x="48" y="{H - 18}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'Hardware: EVGA GTX 1070 8 GB GDDR5 (33–44 W, 0 MiB GUI VRAM) + i5-6500 + 48 GB DDR4-2133 · '
        f'All models native vision + tool calling</text>'
    )
    parts.append(
        f'<text x="{W - 48}" y="{H - 18}" text-anchor="end" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">'
        f'Source: results/*.json + optimization_history.json</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts), W, H


# ---------------------------------------------------------------------------
# CHART 2: Step-by-Step Optimization Progression Waterfall (3 Key Models)
# ---------------------------------------------------------------------------
def render_progression_panel(
    parts: list[str],
    model: dict[str, Any],
    x0: float,
    y0: float,
    w: float,
    h: float,
    theme: dict[str, str],
    subtitle: str,
    summary_badge: str,
    highlight_trap: bool = False,
) -> None:
    steps = model["steps"]
    # Panel frame
    parts.append(
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="14" '
        f'fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1.1"/>'
    )
    # Panel title & subtitle
    parts.append(
        f'<text x="{x0 + 22:.1f}" y="{y0 + 30:.1f}" fill="{theme["text"]}" '
        f'font-family="{FONT_SANS}" font-size="16.5" font-weight="800">'
        f'{esc(model["display_name"])} '
        f'<tspan fill="{theme["text_muted"]}" font-size="13" font-weight="500">({esc(model["arch_label"])})</tspan></text>'
    )
    parts.append(
        f'<text x="{x0 + 22:.1f}" y="{y0 + 50:.1f}" fill="{theme["text_muted"]}" '
        f'font-family="{FONT_SANS}" font-size="12">{esc(subtitle)}</text>'
    )

    # Top-right summary pill
    bw = max(145, len(summary_badge) * 7.6 + 22)
    parts.append(
        pill(
            x0 + w - bw - 18,
            y0 + 14,
            bw,
            26,
            summary_badge,
            theme["badge_green_bg"],
            theme["badge_green_border"],
            theme["badge_green_text"],
            font_size=11.5,
            mono=True,
            weight=800,
        )
    )

    # Inner plot region
    px0 = x0 + 54
    px1 = x0 + w - 24
    py0 = y0 + 74
    py1 = y0 + h - 58
    pw = px1 - px0
    ph = py1 - py0

    max_v = max(float(s["tok_s"]) for s in steps)
    y_max = nice_ceil(max_v * 1.24, 5.0)
    tick_step = 5.0 if y_max <= 25 else 10.0

    def y_pos(v: float) -> float:
        return py1 - (v / y_max) * ph

    # Grid lines
    t = 0.0
    while t <= y_max + 0.001:
        yy = y_pos(t)
        stroke = theme["grid_strong"] if t == 0 else theme["grid"]
        dash = "" if t == 0 else ' stroke-dasharray="3,4"'
        parts.append(
            f'<line x1="{px0:.1f}" y1="{yy:.1f}" x2="{px1:.1f}" y2="{yy:.1f}" '
            f'stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{px0 - 10:.1f}" y="{yy + 4:.1f}" text-anchor="end" fill="{theme["text_muted"]}" '
            f'font-family="{FONT_MONO}" font-size="11">{int(t)}</text>'
        )
        t += tick_step

    n = len(steps)
    col_w = pw / n
    bar_w = min(76.0, max(44.0, col_w * 0.48))

    # First pass: draw connector arrows between consecutive bar tops
    centers: list[tuple[float, float, float, dict[str, Any]]] = []
    for i, st in enumerate(steps):
        cx = px0 + i * col_w + col_w / 2.0
        val = float(st["tok_s"])
        cy = y_pos(val)
        centers.append((cx, cy, val, st))

    for i in range(1, n):
        x_a, y_a, v_a, st_a = centers[i - 1]
        x_b, y_b, v_b, st_b = centers[i]
        delta = v_b - v_a
        is_drop = delta < 0
        line_col = theme["trap_border"] if is_drop else theme["badge_green_border"]
        # Connector path from top-right of bar i-1 to top-left of bar i
        sx = x_a + bar_w / 2.0 + 3
        ex = x_b - bar_w / 2.0 - 3
        if ex > sx + 8:
            mid_y = min(y_a, y_b) - 10
            parts.append(
                f'<path d="M {sx:.1f} {y_a + 2:.1f} Q {(sx + ex) / 2:.1f} {mid_y:.1f} {ex:.1f} {y_b + 2:.1f}" '
                f'fill="none" stroke="{line_col}" stroke-width="1.8" stroke-dasharray="4,3" opacity="0.85"/>'
            )

    # Second pass: draw bars, values, and delta badges
    for i, (cx, cy, val, st) in enumerate(centers):
        kind = st.get("kind", "step")
        if kind == "reference":
            fill = "url(#gradRef)"
            bot_col = "#D97706"
        elif kind == "baseline":
            fill = "url(#gradBaseline)"
            bot_col = theme["baseline_bot"]
        elif kind == "regression":
            fill = "url(#gradTrap)"
            bot_col = theme["trap_bot"]
        elif kind == "best":
            fill = "url(#gradBest)"
            bot_col = theme["best_bot"]
        elif kind == "deployed":
            fill = "url(#gradOptimized)"
            bot_col = theme["opt_bot"]
        else:
            fill = "url(#gradStep)"
            bot_col = theme["step_bot"]

        bx = cx - bar_w / 2.0
        bh = py1 - cy

        parts.append(
            f'<rect x="{bx:.1f}" y="{cy:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="6" fill="{fill}"/>'
        )
        if bh > 8:
            parts.append(
                f'<rect x="{bx:.1f}" y="{py1 - 5:.1f}" width="{bar_w:.1f}" height="5" fill="{bot_col}"/>'
            )
        if kind == "regression":
            parts.append(
                f'<rect x="{bx - 2:.1f}" y="{cy - 2:.1f}" width="{bar_w + 4:.1f}" height="{bh + 3:.1f}" '
                f'rx="7" fill="none" stroke="{theme["trap_border"]}" stroke-width="2" stroke-dasharray="4,3"/>'
            )

        # Value label directly above bar
        val_col = theme["trap_top"] if kind == "regression" else (
            theme["ref_color"] if kind == "reference" else (
                theme["badge_green_text"] if kind == "best" else theme["text"]
            )
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy - 8:.1f}" text-anchor="middle" fill="{val_col}" '
            f'font-family="{FONT_MONO}" font-size="13.5" font-weight="800">{val:.2f}</text>'
        )

        # Delta pill vs previous step
        if i > 0:
            prev_val = centers[i - 1][2]
            delta = val - prev_val
            sign = "+" if delta >= 0 else ""
            d_txt = f"{sign}{delta:.2f}"
            if kind == "regression":
                pct = (delta / prev_val) * 100.0
                d_txt = f"{delta:.2f} ({pct:.0f}%)"
                dw = 86
                bg, bd, fg = theme["trap_bg"], theme["trap_border"], theme["trap_top"]
            elif highlight_trap and centers[i - 1][3].get("kind") == "regression":
                pct = (delta / prev_val) * 100.0
                d_txt = f"+{delta:.2f} (+{pct:.0f}%!)"
                dw = 104
                bg, bd, fg = theme["badge_green_bg"], theme["badge_green_border"], theme["badge_green_text"]
            else:
                dw = 56
                bg, bd, fg = theme["badge_green_bg"], theme["badge_green_border"], theme["badge_green_text"]

            dy = max(py0 - 4, cy - 42)
            parts.append(pill(cx - dw / 2.0, dy, dw, 20, d_txt, bg, bd, fg, font_size=10.5, mono=True, weight=800))

        # X-axis 2-line label
        lbl_col = theme["trap_top"] if kind == "regression" else (
            theme["ref_color"] if kind == "reference" else theme["text"]
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{py1 + 18:.1f}" text-anchor="middle" fill="{lbl_col}" '
            f'font-family="{FONT_SANS}" font-size="12" font-weight="700">{esc(st["label"])}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{py1 + 35:.1f}" text-anchor="middle" fill="{theme["text_muted"]}" '
            f'font-family="{FONT_MONO}" font-size="10.5">{esc(st.get("sublabel", ""))}</text>'
        )

    # Extra dramatic callout on Inkling CPU trap cliff
    if highlight_trap:
        trap_idx = next((idx for idx, s in enumerate(steps) if s.get("kind") == "regression"), None)
        if trap_idx is not None and trap_idx + 1 < len(centers):
            tx, ty, _, _ = centers[trap_idx]
            # Place callout cleanly in open left sky above columns 1-2 (zero overlap with column 3 delta pill!)
            box_w = 188
            box_h = 38
            bx = px0 + 10
            by = py0 + 2
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{box_w}" height="{box_h}" rx="8" '
                f'fill="{theme["trap_bg"]}" stroke="{theme["trap_border"]}" stroke-width="1.2"/>'
            )
            parts.append(
                f'<text x="{bx + box_w / 2:.1f}" y="{by + 15.5:.1f}" text-anchor="middle" '
                f'fill="{theme["trap_top"]}" font-family="{FONT_SANS}" font-size="11" font-weight="800">'
                f'CPU Verification Trap!</text>'
            )
            parts.append(
                f'<text x="{bx + box_w / 2:.1f}" y="{by + 30:.1f}" text-anchor="middle" '
                f'fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="10.2">'
                f'3× looped layers bottleneck DDR4</text>'
            )
            # Clean elbow connector from bottom-right of box straight down to the trap pill
            parts.append(
                f'<path d="M {bx + box_w - 14:.1f} {by + box_h:.1f} L {tx:.1f} {by + box_h + 10:.1f} L {tx:.1f} {ty - 46:.1f}" '
                f'fill="none" stroke="{theme["trap_border"]}" stroke-width="1.4" stroke-dasharray="3,2"/>'
            )


def build_chart2_optimization_waterfall(data: dict[str, Any], theme: dict[str, str]) -> tuple[str, int, int]:
    W, H = 1380, 820
    by_id = {m["id"]: m for m in data["models"]}
    qwen = by_id["qwen4-35b-a3b"]
    gemma = by_id["gemma-4-26b-a4b"]
    inkling = by_id["inkling-2-mini"]

    parts: list[str] = [svg_header(W, H, theme)]

    # Header
    parts.append(
        f'<text x="40" y="50" fill="{theme["text"]}" font-family="{FONT_SANS}" '
        f'font-size="25" font-weight="800" letter-spacing="-0.4">'
        f'Optimization Progression: What Change Unlocked What Gain</text>'
    )
    parts.append(
        f'<text x="40" y="75" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="13.5">'
        f'Step-by-step decode throughput (tok/s) on 8 GB GTX 1070 + 48 GB DDR4-2133 — including failures &amp; architecture-specific wins</text>'
    )

    # Compact legend top-right
    lx, ly = 874, 34
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="466" height="40" rx="10" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>'
    )
    items = [
        ("M4 Ref", "url(#gradRef)", theme["ref_color"]),
        ("Baseline", "url(#gradBaseline)", theme["text_secondary"]),
        ("Step", "url(#gradStep)", theme["text_secondary"]),
        ("CPU Trap", "url(#gradTrap)", theme["trap_top"]),
        ("Best / Peak", "url(#gradBest)", theme["badge_green_text"]),
    ]
    cx = lx + 14
    for label, fill, tcol in items:
        parts.append(f'<rect x="{cx}" y="{ly + 13}" width="12" height="12" rx="3" fill="{fill}"/>')
        parts.append(
            f'<text x="{cx + 17}" y="{ly + 23.5}" fill="{tcol}" font-family="{FONT_SANS}" font-size="11.5" font-weight="700">{label}</text>'
        )
        cx += 17 + len(label) * 6.9 + 18

    # Panel 1 (Top Full Width): Qwen4-35B-A3B
    qwen_ratio = qwen["optimized_tok_s"] / qwen["reference"]["tok_s"]
    render_progression_panel(
        parts,
        qwen,
        x0=36,
        y0=96,
        w=1308,
        h=332,
        theme=theme,
        subtitle="Dynamic --moe-cache-mib 4000 beats static -ncmoe 33 (+3.32 tok/s) · DFlash 71.5% accept",
        summary_badge=f"+{qwen['speedup_pct']:.1f}% vs Base · {qwen_ratio:.2f}× vs M4",
        highlight_trap=False,
    )

    # Panel 2 (Bottom Left): Gemma-4-26B-A4B
    render_progression_panel(
        parts,
        gemma,
        x0=36,
        y0=446,
        w=686,
        h=330,
        theme=theme,
        subtitle="Static -ncmoe 20 beats dynamic MoE cache (+2.88 tok/s) · MTP 89.9% accept",
        summary_badge=f"17.96 → {gemma['optimized_tok_s']:.2f} (+{gemma['speedup_pct']:.1f}%)",
        highlight_trap=False,
    )

    # Panel 3 (Bottom Right): Inkling-2-Mini (Looped MoE)
    peak_x = (inkling.get("peak_tok_s") or inkling["optimized_tok_s"]) / inkling["baseline_tok_s"]
    render_progression_panel(
        parts,
        inkling,
        x0=740,
        y0=446,
        w=604,
        h=330,
        theme=theme,
        subtitle="Looped-MoE Cache Cliff: dspark alone drops 8.80→6.71 before VRAM cache hits 18.77!",
        summary_badge=f"8.80 → 18.77 peak ({peak_x:.2f}×)",
        highlight_trap=True,
    )

    # Footer
    parts.append(
        f'<text x="40" y="{H - 16}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'Key takeaway: Dynamic GPU MoE cache wins on sparse 35B+ &amp; looped MoEs; static -ncmoe layer pinning wins when 26B layers fit cleanly in 8 GB VRAM.</text>'
    )
    parts.append(
        f'<text x="{W - 40}" y="{H - 16}" text-anchor="end" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">'
        f'Editable ledger: optimization_history.json</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts), W, H


# ---------------------------------------------------------------------------
# CHART 3: VRAM Efficiency Frontier (Speed vs Total Params & GPU Power)
# ---------------------------------------------------------------------------
def build_chart3_vram_efficiency(data: dict[str, Any], theme: dict[str, str]) -> tuple[str, int, int]:
    W, H = 1320, 710
    models = data["models"]
    vram_total = int(data["hardware"].get("vram_total_mib", 8192))

    # Distinct high-contrast color per model
    model_colors = {
        "qwen4-35b-a3b": theme["arch_moe"],
        "gemma-4-26b-a4b": theme["arch_gemma"],
        "inkling-2-mini": theme["arch_looped"],
        "nemochonk-nano-95b-a7b": theme["arch_moe_big"],
        "muse-glimmer-1.5-30b": theme["arch_dense"],
    }

    parts: list[str] = [svg_header(W, H, theme)]

    # Header
    parts.append(
        f'<text x="40" y="50" fill="{theme["text"]}" font-family="{FONT_SANS}" '
        f'font-size="25" font-weight="800" letter-spacing="-0.4">'
        f'8 GB VRAM Efficiency Frontier: Speed vs. Model Scale &amp; GPU Power</text>'
    )
    parts.append(
        f'<text x="40" y="76" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="13.5">'
        f'26B–95B Multimodal Models Packed into 7.3–7.9 GB of 2016 GTX 1070 GDDR5 — Running at Just 33–44 W GPU Power</text>'
    )

    # ---- LEFT PANEL: Log-X Parameter Scale vs Decode Speed Bubble Plot ----
    lx0, ly0, lw, lh = 36, 98, 796, 566
    parts.append(
        f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="14" '
        f'fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1.1"/>'
    )
    parts.append(
        f'<text x="{lx0 + 22}" y="{ly0 + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" '
        f'font-size="15.5" font-weight="800">Decode Speed vs. Total Model Parameters (Log Scale)</text>'
    )
    parts.append(
        f'<text x="{lx0 + 22}" y="{ly0 + 49}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="12">'
        f'Hollow circle = Baseline · Arrow = Optimization lift · Bubble size &amp; number = GPU Power (W)</text>'
    )

    px0, py0, px1, py1 = lx0 + 68, ly0 + 70, lx0 + lw - 28, ly0 + lh - 86
    pw, ph = px1 - px0, py1 - py0

    x_min_b, x_max_b = 21.0, 112.0
    max_speed = max(float(m["optimized_tok_s"]) for m in models)
    y_max = max(36.0, nice_ceil(max_speed * 1.15, 4.0))

    def x_pos(params_b: float) -> float:
        t = (math.log(params_b) - math.log(x_min_b)) / (math.log(x_max_b) - math.log(x_min_b))
        return px0 + t * pw

    def y_pos(tok_s: float) -> float:
        return py1 - (tok_s / y_max) * ph

    # Subtle performance zone bands
    y_sweet = y_pos(28.0)
    parts.append(
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{max(0.0, y_sweet - py0):.1f}" '
        f'fill="{theme["zone_sweet"]}" fill-opacity="0.06"/>'
    )
    parts.append(
        f'<text x="{px1 - 10}" y="{py0 + 18}" text-anchor="end" fill="{theme["badge_green_text"]}" '
        f'font-family="{FONT_SANS}" font-size="11" font-weight="700" opacity="0.85">'
        f'Coding Agent Sweet Spot (28+ tok/s)</text>'
    )

    y_read = y_pos(14.0)
    parts.append(
        f'<rect x="{px0}" y="{y_sweet:.1f}" width="{pw}" height="{max(0.0, y_read - y_sweet):.1f}" '
        f'fill="{theme["zone_read"]}" fill-opacity="0.045"/>'
    )
    parts.append(
        f'<text x="{px1 - 10}" y="{y_sweet + 18:.1f}" text-anchor="end" fill="{theme["badge_cyan_text"]}" '
        f'font-family="{FONT_SANS}" font-size="11" font-weight="600" opacity="0.82">'
        f'Real-time Reading Zone (14–28 tok/s)</text>'
    )

    # Horizontal gridlines
    t = 0.0
    while t <= y_max + 0.001:
        yy = y_pos(t)
        stroke = theme["grid_strong"] if t == 0 else theme["grid"]
        dash = "" if t == 0 else ' stroke-dasharray="3,4"'
        parts.append(
            f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{theme["text_muted"]}" '
            f'font-family="{FONT_MONO}" font-size="11.5">{int(t)}</text>'
        )
        t += 4.0 if y_max <= 40 else 8.0

    # Vertical log gridlines
    for tick_b in [25, 30, 35, 50, 70, 100]:
        xx = x_pos(float(tick_b))
        parts.append(
            f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" '
            f'stroke="{theme["grid"]}" stroke-width="1" stroke-dasharray="3,4"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{py1 + 20}" text-anchor="middle" fill="{theme["text_muted"]}" '
            f'font-family="{FONT_MONO}" font-size="11.5">{tick_b}B</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{lx0 + 24}" y="{(py0 + py1) / 2:.1f}" text-anchor="middle" fill="{theme["text_muted"]}" '
        f'font-family="{FONT_SANS}" font-size="12" font-weight="600" '
        f'transform="rotate(-90 {lx0 + 24} {(py0 + py1) / 2:.1f})">Decode Speed (tok/s)</text>'
    )
    parts.append(
        f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 42}" text-anchor="middle" fill="{theme["text_muted"]}" '
        f'font-family="{FONT_SANS}" font-size="12" font-weight="600">Total Model Parameters (Billions, Log Scale)</text>'
    )

    # Custom label anchor offsets to guarantee zero overlap across all 5 models
    label_offsets: dict[str, tuple[float, float, str]] = {
        "qwen4-35b-a3b": (32, -4, "start"),
        "gemma-4-26b-a4b": (-62, -52, "start"),
        "inkling-2-mini": (28, 0, "start"),
        "nemochonk-nano-95b-a7b": (-28, -4, "end"),
        "muse-glimmer-1.5-30b": (26, -2, "start"),
    }

    # Plot baseline ghost circles, arrows, optimized bubbles, and labels
    for m in models:
        mid = m["id"]
        col = model_colors.get(mid, theme["arch_moe"])
        params_b = float(m["total_params_b"])
        base_v = float(m["baseline_tok_s"])
        opt_v = float(m["optimized_tok_s"])
        power_w = float(m["gpu_power_w"])

        cx = x_pos(params_b)
        # Slight horizontal nudge for Gemma (26.0B) vs Inkling (26.4B) just to make vertical arrows distinct
        if mid == "gemma-4-26b-a4b":
            cx -= 6
        elif mid == "inkling-2-mini":
            cx += 6

        cy_base = y_pos(base_v)
        cy_opt = y_pos(opt_v)
        # Bubble radius proportional to power (33W -> 18px, 44W -> 24px)
        r = 16.5 + (power_w - 30.0) * 0.52

        # Baseline hollow circle
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy_base:.1f}" r="6" fill="{theme["panel"]}" '
            f'stroke="{col}" stroke-width="2" stroke-dasharray="3,2" opacity="0.8"/>'
        )

        # Upward lift line from baseline to optimized bubble
        if cy_base - (cy_opt + r + 4) > 4:
            parts.append(
                f'<line x1="{cx:.1f}" y1="{cy_base - 7:.1f}" x2="{cx:.1f}" y2="{cy_opt + r + 3:.1f}" '
                f'stroke="{col}" stroke-width="2" stroke-dasharray="4,3" opacity="0.75"/>'
            )
            # Arrowhead pointing up into bubble
            ay = cy_opt + r + 3
            parts.append(
                f'<polygon points="{cx:.1f},{ay - 1:.1f} {cx - 4.5:.1f},{ay + 7:.1f} {cx + 4.5:.1f},{ay + 7:.1f}" '
                f'fill="{col}" opacity="0.85"/>'
            )

        # Outer halo ring
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy_opt:.1f}" r="{r + 4.5:.1f}" fill="{col}" fill-opacity="0.16"/>'
        )
        # Solid main bubble
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy_opt:.1f}" r="{r:.1f}" fill="{col}" '
            f'stroke="{theme["bg"]}" stroke-width="2"/>'
        )
        # Power reading inside bubble
        parts.append(
            f'<text x="{cx:.1f}" y="{cy_opt + 4:.1f}" text-anchor="middle" fill="{theme["bubble_text"]}" '
            f'font-family="{FONT_MONO}" font-size="11.5" font-weight="800">{power_w:.0f}W</text>'
        )

        # Crisp callout label
        dx, dy, anchor = label_offsets.get(mid, (26, 0, "start"))
        tx = cx + dx
        ty = cy_opt + dy
        parts.append(
            f'<text x="{tx:.1f}" y="{ty - 3:.1f}" text-anchor="{anchor}" fill="{theme["text"]}" '
            f'font-family="{FONT_SANS}" font-size="13" font-weight="800">{esc(m["short_name"])}</text>'
        )
        sub_line = f'{opt_v:.2f} tok/s · {m["total_params_b"]:g}B ({m["active_params_b"]:g}B act.)'
        if m["architecture"] == "Dense":
            sub_line = f'{opt_v:.2f} tok/s · 30B Dense'
        elif m["architecture"] == "Looped MoE":
            sub_line = f'{opt_v:.2f} tok/s (18.77 peak) · Looped'
        parts.append(
            f'<text x="{tx:.1f}" y="{ty + 13:.1f}" text-anchor="{anchor}" fill="{theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="11">{esc(sub_line)}</text>'
        )

    # Compact legend at bottom of left panel
    leg_y = ly0 + lh - 24
    leg_items = [
        ("Sparse MoE (26B–35B)", theme["arch_moe"]),
        ("95B Frontier MoE", theme["arch_moe_big"]),
        ("Looped MoE", theme["arch_looped"]),
        ("Dense 30B", theme["arch_dense"]),
    ]
    lx_cur = px0
    for lbl, col in leg_items:
        parts.append(f'<circle cx="{lx_cur + 5}" cy="{leg_y - 4}" r="5" fill="{col}"/>')
        parts.append(
            f'<text x="{lx_cur + 15}" y="{leg_y}" fill="{theme["text_secondary"]}" '
            f'font-family="{FONT_SANS}" font-size="11.5" font-weight="600">{lbl}</text>'
        )
        lx_cur += 24 + len(lbl) * 6.8 + 16

    # ---- RIGHT PANEL: 8 GB VRAM Packing & Power Efficiency Breakdown ----
    rx0, ry0, rw, rh = 850, 98, 434, 566
    parts.append(
        f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="14" '
        f'fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1.1"/>'
    )
    parts.append(
        f'<text x="{rx0 + 22}" y="{ry0 + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" '
        f'font-size="15.5" font-weight="800">8 GB VRAM Packing &amp; Power Efficiency</text>'
    )
    parts.append(
        f'<text x="{rx0 + 22}" y="{ry0 + 49}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="12">'
        f'Baseline VRAM (slate) + MoE Cache / Draft (color) vs 8,192 MiB cap</text>'
    )

    bar_x = rx0 + 22
    bar_max_w = rw - 44
    row_start_y = ry0 + 78
    row_h = 74

    # Sort right panel by tok/s descending (same clean order as models list)
    for idx, m in enumerate(models):
        ry = row_start_y + idx * row_h
        col = model_colors.get(m["id"], theme["arch_moe"])
        base_vram = int(m["baseline_vram_mib"])
        opt_vram = int(m["optimized_vram_mib"])
        power_w = float(m["gpu_power_w"])
        tok_per_w = float(m["optimized_tok_s"]) / power_w if power_w > 0 else 0.0
        pct_used = opt_vram / vram_total * 100.0

        # Row title + power/efficiency badge
        parts.append(
            f'<circle cx="{bar_x + 5}" cy="{ry + 6}" r="4.5" fill="{col}"/>'
        )
        parts.append(
            f'<text x="{bar_x + 16}" y="{ry + 10}" fill="{theme["text"]}" '
            f'font-family="{FONT_SANS}" font-size="13.5" font-weight="700">{esc(m["short_name"])}</text>'
        )

        eff_txt = f"{power_w:.1f} W · {tok_per_w:.2f} tok/s/W"
        ew = 148
        parts.append(
            pill(
                bar_x + bar_max_w - ew,
                ry - 6,
                ew,
                21,
                eff_txt,
                theme["pill_bg"],
                theme["pill_border"],
                theme["text_secondary"],
                font_size=10.8,
                mono=True,
                weight=700,
            )
        )

        # VRAM stacked progress bar
        by = ry + 22
        bh = 16
        parts.append(
            f'<rect x="{bar_x}" y="{by}" width="{bar_max_w}" height="{bh}" rx="6" fill="{theme["vram_track"]}"/>'
        )
        w_base = min(bar_max_w, (base_vram / vram_total) * bar_max_w)
        w_opt = min(bar_max_w, (opt_vram / vram_total) * bar_max_w)

        # Optimized total bar first (colored)
        parts.append(
            f'<rect x="{bar_x}" y="{by}" width="{w_opt:.1f}" height="{bh}" rx="6" fill="{col}" fill-opacity="0.88"/>'
        )
        # Baseline segment overlaid on left (slate)
        parts.append(
            f'<rect x="{bar_x}" y="{by}" width="{w_base:.1f}" height="{bh}" rx="6" fill="{theme["vram_base"]}"/>'
        )
        if w_opt > w_base + 4 and w_base > 8:
            # Crisp seam between baseline and newly utilized VRAM
            parts.append(
                f'<rect x="{bar_x + w_base - 4:.1f}" y="{by}" width="4" height="{bh}" fill="{theme["vram_base"]}"/>'
            )

        # 8,192 MiB ceiling tick at right edge
        parts.append(
            f'<line x1="{bar_x + bar_max_w}" y1="{by - 2}" x2="{bar_x + bar_max_w}" y2="{by + bh + 2}" '
            f'stroke="{theme["text_muted"]}" stroke-width="1.5"/>'
        )

        # VRAM detail caption
        added = max(0, opt_vram - base_vram)
        parts.append(
            f'<text x="{bar_x}" y="{by + 31}" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.8">'
            f'{base_vram:,} → {opt_vram:,} MiB (+{added:,} MiB reclaimed)</text>'
        )
        parts.append(
            f'<text x="{bar_x + bar_max_w}" y="{by + 31}" text-anchor="end" fill="{theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="10.8" font-weight="700">{pct_used:.1f}% of 8 GB</text>'
        )

    # Bottom highlight card inside right panel
    best_eff = max(models, key=lambda x: float(x["optimized_tok_s"]) / float(x["gpu_power_w"]))
    best_eff_val = float(best_eff["optimized_tok_s"]) / float(best_eff["gpu_power_w"])
    nemo = next((m for m in models if m["id"] == "nemochonk-nano-95b-a7b"), models[-1])
    sum_y = ry0 + rh - 102
    parts.append(
        f'<rect x="{bar_x}" y="{sum_y}" width="{bar_max_w}" height="82" rx="10" '
        f'fill="{theme["badge_green_bg"]}" stroke="{theme["badge_green_border"]}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{bar_x + 14}" y="{sum_y + 23}" fill="{theme["badge_green_text"]}" '
        f'font-family="{FONT_SANS}" font-size="12.5" font-weight="800">'
        f'Why 8 GB Pascal Still Punches Above Its Weight</text>'
    )
    parts.append(
        f'<text x="{bar_x + 14}" y="{sum_y + 44}" fill="{theme["text_secondary"]}" '
        f'font-family="{FONT_SANS}" font-size="11.5">'
        f'• Peak efficiency: <tspan font-weight="700" fill="{theme["text"]}">{best_eff_val:.2f} tok/s/W</tspan> '
        f'({esc(best_eff["short_name"])} @ {best_eff["gpu_power_w"]:.1f} W)</text>'
    )
    parts.append(
        f'<text x="{bar_x + 14}" y="{sum_y + 64}" fill="{theme["text_secondary"]}" '
        f'font-family="{FONT_SANS}" font-size="11.5">'
        f'• <tspan font-weight="700" fill="{theme["text"]}">95B MoE @ {nemo["optimized_tok_s"]:.2f} tok/s</tspan> '
        f'using just {nemo["gpu_power_w"]:.1f} W &amp; {nemo["optimized_vram_mib"]:,} MiB VRAM</text>'
    )

    # Footer
    parts.append(
        f'<text x="40" y="{H - 16}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'GTX 1070 TDP is 150 W — sparse MoE hybrid decode draws only 33–44 W (22–29% TDP) at 59–64 °C while filling 90–96% of 256 GB/s GDDR5.</text>'
    )
    parts.append(
        f'<text x="{W - 40}" y="{H - 16}" text-anchor="end" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">'
        f'Source: results/*.json + optimization_history.json</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts), W, H


# ---------------------------------------------------------------------------
# High-DPI PNG Rendering (auto-detect cairosvg / rsvg-convert / inkscape / macOS Swift WKWebView)
# ---------------------------------------------------------------------------
SWIFT_BATCH_RENDERER = r'''
import Cocoa
import WebKit

struct Job {
    let svgPath: String
    let pngPath: String
    let width: CGFloat
    let height: CGFloat
    let scale: CGFloat
}

var jobs: [Job] = []
let args = CommandLine.arguments
var i = 1
while i + 4 < args.count {
    let svg = args[i]
    let png = args[i + 1]
    let w = CGFloat(Double(args[i + 2]) ?? 1280)
    let h = CGFloat(Double(args[i + 3]) ?? 720)
    let s = CGFloat(Double(args[i + 4]) ?? 2.0)
    jobs.append(Job(svgPath: svg, pngPath: png, width: w, height: h, scale: s))
    i += 5
}

if jobs.isEmpty {
    exit(0)
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)

class BatchRenderer: NSObject, WKNavigationDelegate {
    let jobs: [Job]
    var idx = 0
    var wv: WKWebView!

    init(jobs: [Job]) {
        self.jobs = jobs
        super.init()
        let cfg = WKWebViewConfiguration()
        self.wv = WKWebView(frame: NSRect(x: 0, y: 0, width: 1280, height: 720), configuration: cfg)
        self.wv.navigationDelegate = self
        self.wv.setValue(false, forKey: "drawsBackground")
    }

    func startNext() {
        if idx >= jobs.count {
            exit(0)
        }
        let job = jobs[idx]
        wv.frame = NSRect(x: 0, y: 0, width: job.width, height: job.height)
        guard let svgData = try? String(contentsOfFile: job.svgPath, encoding: .utf8) else {
            fputs("ERR: could not read \(job.svgPath)\n", stderr)
            exit(1)
        }
        let html = "<!doctype html><html><body style=\"margin:0;padding:0;background:transparent;overflow:hidden;width:\(Int(job.width))px;height:\(Int(job.height))px;\">\(svgData)</body></html>"
        wv.loadHTMLString(html, baseURL: nil)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let job = jobs[idx]
        let cfg = WKSnapshotConfiguration()
        cfg.rect = CGRect(x: 0, y: 0, width: job.width, height: job.height)
        cfg.snapshotWidth = NSNumber(value: Double(job.width * job.scale))
        webView.takeSnapshot(with: cfg) { img, err in
            if let err = err {
                fputs("ERR: snapshot \(job.svgPath): \(err)\n", stderr)
                exit(1)
            }
            guard let img = img,
                  let tiff = img.tiffRepresentation,
                  let rep = NSBitmapImageRep(data: tiff),
                  let png = rep.representation(using: .png, properties: [:]) else {
                fputs("ERR: png encoding failed for \(job.svgPath)\n", stderr)
                exit(1)
            }
            do {
                try png.write(to: URL(fileURLWithPath: job.pngPath))
                print("PNG \(job.pngPath) (\(rep.pixelsWide)x\(rep.pixelsHigh))")
            } catch {
                fputs("ERR: write failed \(job.pngPath): \(error)\n", stderr)
                exit(1)
            }
            self.idx += 1
            self.startNext()
        }
    }
}

let renderer = BatchRenderer(jobs: jobs)
renderer.startNext()
app.run()
'''


def render_pngs(jobs: list[tuple[Path, Path, int, int]], scale: float = 2.0) -> str:
    """Render SVG files to high-DPI PNG using the best available backend."""
    if not jobs:
        return "none"

    # 1. cairosvg
    try:
        import cairosvg  # type: ignore

        for svg_path, png_path, w, h in jobs:
            cairosvg.svg2png(
                url=str(svg_path),
                write_to=str(png_path),
                output_width=int(w * scale),
                output_height=int(h * scale),
            )
            print(f"PNG {png_path} ({int(w * scale)}x{int(h * scale)}) [cairosvg]")
        return "cairosvg"
    except ImportError:
        pass

    # 2. rsvg-convert
    if shutil.which("rsvg-convert"):
        for svg_path, png_path, w, h in jobs:
            subprocess.run(
                [
                    "rsvg-convert",
                    "-w",
                    str(int(w * scale)),
                    "-h",
                    str(int(h * scale)),
                    "-o",
                    str(png_path),
                    str(svg_path),
                ],
                check=True,
            )
            print(f"PNG {png_path} ({int(w * scale)}x{int(h * scale)}) [rsvg-convert]")
        return "rsvg-convert"

    # 3. inkscape
    if shutil.which("inkscape"):
        for svg_path, png_path, w, h in jobs:
            subprocess.run(
                [
                    "inkscape",
                    str(svg_path),
                    "--export-type=png",
                    f"--export-filename={png_path}",
                    f"--export-width={int(w * scale)}",
                    f"--export-height={int(h * scale)}",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"PNG {png_path} ({int(w * scale)}x{int(h * scale)}) [inkscape]")
        return "inkscape"

    # 4. macOS native Swift + WebKit (exact Retina vector rendering, zero installs)
    if sys.platform == "darwin" and shutil.which("swift"):
        with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False, encoding="utf-8") as tf:
            tf.write(SWIFT_BATCH_RENDERER)
            swift_path = tf.name
        try:
            cmd = ["swift", swift_path]
            for svg_path, png_path, w, h in jobs:
                cmd.extend([str(svg_path), str(png_path), str(w), str(h), str(scale)])
            subprocess.run(cmd, check=True)
            return "swift-webkit"
        finally:
            try:
                os.unlink(swift_path)
            except OSError:
                pass

    print("[warn] No PNG renderer found (install cairosvg or rsvg-convert); SVG files generated only.", file=sys.stderr)
    return "svg-only"


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Generate publication-grade SVG + 2x Retina PNG benchmark charts."
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=script_dir / "optimization_history.json",
        help="Path to optimization_history.json ledger.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/Users/macmini/local_model/results"),
        help="Directory containing baseline_*.json and optimized_all5.json.",
    )
    parser.add_argument(
        "--extra-results",
        type=Path,
        nargs="*",
        default=[],
        help="Optional extra benchmark JSON files (e.g. Track 4 / Track 1 / Track 2 runs) to merge on top.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=script_dir,
        help="Output directory for generated SVG and PNG charts.",
    )
    parser.add_argument(
        "--theme",
        choices=["dark", "light", "both"],
        default="both",
        help="Color theme: 'dark' (universal framed dark card), 'light', or 'both' (dark at root + light/ subfolder).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="PNG rasterization scale factor (default: 2.0 for 2x Retina).",
    )
    parser.add_argument(
        "--svg-only",
        action="store_true",
        help="Skip PNG rasterization and write SVGs only.",
    )
    args = parser.parse_args()

    data = load_and_merge_data(args.history, args.results_dir, args.extra_results)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("chart1_baseline_vs_optimized", build_chart1_baseline_vs_optimized),
        ("chart2_optimization_waterfall", build_chart2_optimization_waterfall),
        ("chart3_vram_efficiency", build_chart3_vram_efficiency),
    ]

    png_jobs: list[tuple[Path, Path, int, int]] = []

    def generate_for_theme(theme_name: str, target_dir: Path, suffix: str = "") -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        theme = THEMES[theme_name]
        for base_name, fn in builders:
            svg_str, w, h = fn(data, theme)
            svg_path = target_dir / f"{base_name}{suffix}.svg"
            png_path = target_dir / f"{base_name}{suffix}.png"
            svg_path.write_text(svg_str, encoding="utf-8")
            print(f"SVG {svg_path} ({w}x{h}) [{theme_name}]")
            png_jobs.append((svg_path, png_path, w, h))

    if args.theme == "dark":
        generate_for_theme("dark", args.out_dir)
    elif args.theme == "light":
        generate_for_theme("light", args.out_dir)
    else:
        # Primary dark-card charts at root + light-mode variants in light/ subfolder
        generate_for_theme("dark", args.out_dir)
        generate_for_theme("light", args.out_dir / "light", suffix="_light")

    if not args.svg_only:
        backend = render_pngs(png_jobs, scale=args.scale)
        print(f"Done! Rendered {len(png_jobs)} charts (SVG + {args.scale:g}x PNG via {backend}).")
    else:
        print(f"Done! Rendered {len(png_jobs)} SVG charts.")

    print("Merged result JSONs:", ", ".join(data.get("_loaded_result_files", [])) or "(history only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
