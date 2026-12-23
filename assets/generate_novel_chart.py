#!/usr/bin/env python3
"""Generate Chart 4: Honest Novel-Prompt & -lm none vs -lm auto Benchmarks on build-winner."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_charts import FONT_MONO, FONT_SANS, THEMES, render_pngs


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def build_chart4_novel_honest(novel_data: dict, theme: dict[str, str]) -> tuple[str, int, int]:
    W, H = 1280, 790
    arms = novel_data["arms"]

    # Panel A (left): Qwen4-35B-A3B Ablation (-lm auto vs -lm none vs -ncmoe 33 vs +ngram)
    qwen_rows = [
        ("Arm E: -lm auto + dflash,ngram", arms["qwen4_armE_lm_auto_dflash_ngram"], "#64748B", False),
        ("Arm B: -lm none + dflash", arms["qwen4_armB_lm_none_dflash"], "#64748B", False),
        ("Arm C: -ncmoe 33 -lm none", arms["qwen4_armC_ncmoe33_lm_none_dflash"], "#38BDF8", False),
        ("Arm A: -lm auto + dflash", arms["qwen4_armA_lm_auto_dflash"], "#38BDF8", False),
        ("Arm D: -lm none + dflash,ngram", arms["qwen4_armD_lm_none_dflash_ngram"], "#34D399", True),
    ]

    # Panel B (right): All 4 Models — Deployed Winner vs -lm Trap on Honest Novel Prompts
    model_rows = [
        ("Gemma-4-26B (-ncmoe 20, -lm none)", arms["gemma4_ncmoe20_lm_none_mtp"], "#34D399", "WINNER · 328 tok/s 8.7K pp"),
        ("Inkling-2-Mini (cpu-share 0.95, -lm auto)", arms["inkling_cache3600_lm_auto_dspark"], "#22D3EE", "WINNER · Track 1 Loop (20.6 @10K)"),
        ("Inkling-2-Mini (cpu-share 0.95, -lm none)", arms["inkling_cache3600_lm_none_dspark"], "#F59E0B", "10K regressed 20.6 -> 10.4"),
        ("NemoChonk-95B (cpu-share 0.95, -lm auto)", arms["nemochonk_cache2400_lm_auto"], "#A78BFA", "WINNER · 13.4 @5.7K"),
        ("NemoChonk-95B (cpu-share 0.95, -lm none)", arms["nemochonk_cache2400_lm_none"], "#FB7185", "TRAP (-72% collapse!)"),
        ("Qwen4-35B (cache 4G, -lm none, dflash+ng)", arms["qwen4_armD_lm_none_dflash_ngram"], "#34D399", "WINNER · 286 pp / 14.5 @8K"),
    ]

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f'<defs>\n'
        f'  <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">'
        f'    <stop offset="0%" stop-color="#0D1117"/><stop offset="100%" stop-color="#111827"/>'
        f'  </linearGradient>\n'
        f'</defs>\n'
        f'<rect width="{W}" height="{H}" rx="16" fill="url(#bgGrad)" stroke="{theme["border"]}" stroke-width="1.5"/>\n'
    )

    # Header
    parts.append(
        f'<text x="36" y="46" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="24" font-weight="700">'
        f'Honest Novel-Prompt Benchmarks on build-winner (GTX 1070 8 GB, sm_61)</text>\n'
        f'<text x="36" y="72" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="13.5">'
        f'3 genuinely distinct coding/reasoning prompts (intervals, SQL 7d DAU, asyncio pool) — ZERO repeats — plus 8K/6K long-context needle test</text>\n'
    )

    # Top badge
    parts.append(
        f'<rect x="920" y="24" width="328" height="36" rx="18" fill="{theme["badge_green_bg"]}" stroke="{theme["badge_green_border"]}" stroke-width="1.2"/>\n'
        f'<text x="1084" y="47" text-anchor="middle" fill="{theme["badge_green_text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
        f'5c9cd37 · 61-real · Track 1 + Track 2</text>\n'
    )

    # ---------------- PANEL A: Left (Qwen4 -lm / -ncmoe / ngram Ablation) ----------------
    px, py, pw, ph = 32, 96, 595, 610
    parts.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{px + 20}" y="{py + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="16" font-weight="700">'
        f'A. Qwen4-35B-A3B Ablation: -lm auto vs -lm none vs -ncmoe 33</text>\n'
        f'<text x="{px + 20}" y="{py + 50}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="12">'
        f'In-graph MoE cache (-lm none) + stacked dflash,ngram-cache wins every metric</text>\n'
    )

    # Legend for Panel A
    parts.append(
        f'<rect x="{px + 20}" y="{py + 64}" width="12" height="12" rx="3" fill="#34D399"/>'
        f'<text x="{px + 38}" y="{py + 74}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.5">Novel 3-Prompt Mean (tok/s)</text>'
        f'<rect x="{px + 235}" y="{py + 64}" width="12" height="12" rx="3" fill="#38BDF8"/>'
        f'<text x="{px + 253}" y="{py + 74}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.5">8K Long-Context Decode (tok/s)</text>\n'
    )

    bar_x = px + 22
    bar_max_w = 430
    scale_a = 18.0  # tok/s max on left chart
    row_y = py + 102
    row_h = 94

    # Vertical gridlines Panel A
    for tick in (0, 5, 10, 15):
        gx = bar_x + (tick / scale_a) * bar_max_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{py + 90}" x2="{gx:.1f}" y2="{py + ph - 48}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{py + ph - 30}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">{tick}</text>\n'
        )
    parts.append(
        f'<text x="{bar_x + bar_max_w / 2:.1f}" y="{py + ph - 12}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">Decode Throughput (tok/s, higher is better)</text>\n'
    )

    for idx, (label, arm, color, is_win) in enumerate(qwen_rows):
        y = row_y + idx * row_h
        novel_mean = arm["novel_mean_tg"]
        lc_tg = arm["long_context"]["cold_prefill"]["gen_tok_per_s"]
        lc_pp = arm["long_context"]["cold_prefill"]["prompt_tok_per_s"]

        if is_win:
            parts.append(
                f'<rect x="{px + 12}" y="{y - 16}" width="{pw - 24}" height="{row_h - 8}" rx="8" '
                f'fill="#0F2E24" fill-opacity="0.45" stroke="#10B981" stroke-width="1"/>\n'
            )

        title_col = "#34D399" if is_win else theme["text"]
        parts.append(
            f'<text x="{bar_x}" y="{y + 2}" fill="{title_col}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700">{esc(label)}</text>\n'
            f'<text x="{px + pw - 20}" y="{y + 2}" text-anchor="end" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">8K pp: {lc_pp:.0f} tok/s</text>\n'
        )

        # Bar 1: Novel mean
        w1 = max(4.0, (novel_mean / scale_a) * bar_max_w)
        parts.append(
            f'<rect x="{bar_x}" y="{y + 12}" width="{w1:.1f}" height="20" rx="4" fill="{color}"/>\n'
            f'<text x="{bar_x + w1 + 8:.1f}" y="{y + 26}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
            f'{novel_mean:.2f} tok/s novel</text>\n'
        )

        # Bar 2: 8K decode
        w2 = max(4.0, (lc_tg / scale_a) * bar_max_w)
        bar2_col = "#22D3EE" if is_win else "#0284C7"
        parts.append(
            f'<rect x="{bar_x}" y="{y + 38}" width="{w2:.1f}" height="18" rx="4" fill="{bar2_col}" fill-opacity="0.88"/>\n'
            f'<text x="{bar_x + w2 + 8:.1f}" y="{y + 51}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="11.5">'
            f'{lc_tg:.2f} tok/s @ 8K</text>\n'
        )

    # ---------------- PANEL B: Right (All Models Honest Novel Speed & -lm Trap) ----------------
    rx, ry, rw, rh = 648, 96, 600, 610
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{rx + 20}" y="{ry + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="16" font-weight="700">'
        f'B. All 4 Models: Honest Novel Speed &amp; -lm none + cpu-share Trap</text>\n'
        f'<text x="{rx + 20}" y="{ry + 50}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'Gemma-4 leads novel prompts (28.1 tok/s); -lm none + cpu-share 0.95 traps NemoChonk (-72%)</text>\n'
    )

    rbar_x = rx + 22
    rbar_max_w = 420
    scale_b = 32.0
    rrow_y = ry + 92
    rrow_h = 80

    for tick in (0, 10, 20, 30):
        gx = rbar_x + (tick / scale_b) * rbar_max_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{ry + 76}" x2="{gx:.1f}" y2="{ry + rh - 48}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{ry + rh - 30}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">{tick}</text>\n'
        )
    parts.append(
        f'<text x="{rbar_x + rbar_max_w / 2:.1f}" y="{ry + rh - 12}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">Honest 3-Prompt Novel Mean Decode (tok/s)</text>\n'
    )

    for idx, (label, arm, color, note) in enumerate(model_rows):
        y = rrow_y + idx * rrow_h
        mean_tg = arm["novel_mean_tg"]
        mn = arm["novel_min_tg"]
        mx = arm["novel_max_tg"]
        is_trap = "TRAP" in note

        if is_trap:
            parts.append(
                f'<rect x="{rx + 12}" y="{y - 14}" width="{rw - 24}" height="{rrow_h - 10}" rx="8" '
                f'fill="{theme["trap_bg"]}" fill-opacity="0.65" stroke="{theme["trap_border"]}" stroke-width="1"/>\n'
            )

        parts.append(
            f'<text x="{rbar_x}" y="{y + 2}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{esc(label)}</text>\n'
            f'<text x="{rx + rw - 20}" y="{y + 2}" text-anchor="end" fill="{color}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">{esc(note)}</text>\n'
        )
        w = max(6.0, (mean_tg / scale_b) * rbar_max_w)
        parts.append(
            f'<rect x="{rbar_x}" y="{y + 12}" width="{w:.1f}" height="24" rx="5" fill="{color}"/>\n'
            f'<text x="{rbar_x + w + 8:.1f}" y="{y + 29}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700">'
            f'{mean_tg:.2f} tok/s</text>\n'
            f'<text x="{rbar_x + w + 102:.1f}" y="{y + 29}" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.5">'
            f'[{mn:.1f}–{mx:.1f}]</text>\n'
        )

    # Footer callout
    parts.append(
        f'<rect x="32" y="722" width="{W - 64}" height="48" rx="10" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="50" y="743" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="12.5" font-weight="700">'
        f'Key Takeaway:</text>\n'
        f'<text x="148" y="743" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12.5">'
        f'Use -lm none ONLY when --moe-cache-cpu-share is 0 (Qwen4: +110% novel / +80% 8K) or static -ncmoe (Gemma-4: 28.1 novel / 328 pp).</text>\n'
        f'<text x="50" y="761" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.8">'
        f'When --moe-cache-cpu-share 0.95 is active on a 4-core CPU (Inkling, NemoChonk), keep -lm auto to avoid 2-free-CPU carry contention &amp; CUDA_Host pinning overhead.</text>\n'
    )

    parts.append("</svg>\n")
    return "".join(parts), W, H


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    novel_data = json.loads((root / "results/novel_prompt_winner.json").read_text())
    svg_str, w, h = build_chart4_novel_honest(novel_data, THEMES["dark"])
    out_dir = root / "assets"
    svg_path = out_dir / "chart4_novel_prompt_honest.svg"
    png_path = out_dir / "chart4_novel_prompt_honest.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    print(f"SVG {svg_path} ({w}x{h})")
    backend = render_pngs([(svg_path, png_path, w, h)], scale=2.0)
    print(f"PNG {png_path} ({w*2}x{h*2}) [{backend}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
