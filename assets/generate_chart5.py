#!/usr/bin/env python3
"""Generate Chart 5: M4 Mac mini (Splash 1.9.1 + DFlash2 vs MoEShift alpha.12)
vs 2016 GTX 1070 (Track 3D, Loyal-6GB, Muse-Glimmer-1.5 8 GB).

Reads real-hardware benchmark JSONs from results/ and renders a crisp 2x Retina
dark-mode PNG matching charts 1-4 into charts/chart5_m4_splash_vs_gtx1070.png.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_charts import FONT_MONO, FONT_SANS, THEMES, render_pngs


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def build_chart5(
    m4_data: dict,
    loyal_data: dict,
    track3_data: dict,
    track3d_data: dict,
    theme: dict[str, str],
) -> tuple[str, int, int]:
    W, H = 1280, 810

    m4_arms = m4_data["arms"]
    m4_ref = m4_data["reference_baselines"]

    qwen_old_m4 = m4_ref["m4_old_moeshift_alpha8_qwen4_q4_k_m"]["tok_per_s"]
    qwen_ms_def = m4_arms["moeshift_alpha12_qwen4_q4_default"]
    qwen_ms_tun = m4_arms["moeshift_alpha12_qwen4_q4_tuned"]
    qwen_splash = m4_arms["splash_191_qwen4_q4_dflash2"]
    ink_splash = m4_arms["splash_191_inkling2_iq3xxs_dflash2"]

    qwen_1070_3d = track3d_data["controlled_full_speed_summary"]["qwen4_35b_a3b"][
        "track3d_blocks2_full_speed"
    ]
    qwen_1070_novel = qwen_1070_3d["novel_mean_tg"]
    qwen_1070_4k_pp = qwen_1070_3d["lc_4k_pp"]
    qwen_1070_4k_tg = qwen_1070_3d["lc_4k_tg"]

    gemma_1070_novel = m4_ref["gtx1070_gemma4_26b_a4b"]["novel_mean_tg"]
    gemma_1070_8k_pp = m4_ref["gtx1070_gemma4_26b_a4b"]["long_8k_pp"]
    gemma_1070_8k_tg = m4_ref["gtx1070_gemma4_26b_a4b"]["long_8k_tg"]

    ink_1070_novel = m4_ref["gtx1070_track3d_inkling_q4_k_m"]["novel_mean_tg"]
    ink_1070_8k_tg = m4_ref["gtx1070_track3d_inkling_q4_k_m"]["long_8k_tg"]

    muse_8gb_arms = track3_data["mission2_muse_glimmer_8gb"]["arms"]
    muse_8gb_novel = muse_8gb_arms["muse8gb_c8192_winner"]["novel_mean_tg"]
    muse_8gb_c32k_novel = muse_8gb_arms["muse8gb_c32768_track3"]["novel_mean_tg"]
    muse_q4_baseline = track3_data["mission2_muse_glimmer_8gb"]["baseline_q4_xl_14_6gb_tok_s"]

    loyal_c8 = loyal_data["context_arms"]["c8192"]
    loyal_novel = loyal_c8["novel_summary"]["mean_tg_tok_s"]
    loyal_8k_pp = loyal_c8["needle_8k"]["cold_prefill"]["pp_tok_s"]
    loyal_8k_tg = loyal_c8["needle_8k"]["cold_prefill"]["tg_tok_s"]
    loyal_32k_vram = loyal_data["context_arms"]["c32768"]["smoke_prompt"]["gpu"]["peak_vram_mib"]

    # Panel A: Identical 33 GB Qwen4-35B-A3B-UD-Q4_K_M Head-to-Head (Novel + 4K Decode)
    panel_a_rows = [
        {
            "label": "M4 MoEShift alpha.12 (default)",
            "sub": "t=8, SSD streaming, 6.1 GB RSS",
            "novel": qwen_ms_def["novel_mean_tg"],
            "lc": qwen_ms_def["long_context"]["gen_tok_per_s"],
            "pp": qwen_ms_def["long_context"]["prompt_tok_per_s"],
            "novel_col": "#64748B",
            "lc_col": "#475569",
            "badge": "default config",
            "badge_col": "#94A3B8",
            "highlight": False,
        },
        {
            "label": "M4 MoEShift alpha.12 (tuned)",
            "sub": "t=10, PREFETCH_READ=0, 6.1 GB RSS",
            "novel": qwen_ms_tun["novel_mean_tg"],
            "lc": qwen_ms_tun["long_context"]["gen_tok_per_s"],
            "pp": qwen_ms_tun["long_context"]["prompt_tok_per_s"],
            "novel_col": "#64748B",
            "lc_col": "#475569",
            "badge": f"old alpha.8: {qwen_old_m4:.2f}",
            "badge_col": "#F59E0B",
            "highlight": False,
        },
        {
            "label": "GTX 1070 Track 3D (llama.cpp)",
            "sub": "cache 4G, -lm none, dflash+ng, 44 W",
            "novel": qwen_1070_novel,
            "lc": qwen_1070_4k_tg,
            "pp": qwen_1070_4k_pp,
            "novel_col": "#38BDF8",
            "lc_col": "#0284C7",
            "badge": "43.2 warm repeat",
            "badge_col": "#38BDF8",
            "highlight": False,
        },
        {
            "label": "M4 Splash 1.9.1 + DFlash2",
            "sub": "43% Metal cache + PLE SSD, 16.7 GB",
            "novel": qwen_splash["novel_mean_tg"],
            "lc": qwen_splash["long_context"]["gen_tok_per_s"],
            "pp": qwen_splash["long_context"]["prompt_tok_per_s"],
            "novel_col": "#34D399",
            "lc_col": "#22D3EE",
            "badge": f"{qwen_splash['novel_mean_tg'] / qwen_ms_tun['novel_mean_tg']:.2f}× vs MoEShift",
            "badge_col": "#34D399",
            "highlight": True,
        },
    ]

    # Panel B: Full Dec 2026 Frontier (Novel-Prompt Mean tok/s across both machines)
    panel_b_rows = [
        (
            "M4 Splash 1.9.1 · Inkling-2-Mini",
            "UD-IQ3_XXS · 100% RAM · 45.1 @ 5K · 0.43s TTFT",
            ink_splash["novel_mean_tg"],
            "#34D399",
            "14.98 GB unified",
        ),
        (
            "GTX 1070 · Gemma-4-26B-A4B",
            "-ncmoe 20 + mtp · 328 pp / 23.9 @ 8.7K",
            gemma_1070_novel,
            "#22D3EE",
            "15.6 GB · 36.8 W",
        ),
        (
            "M4 Splash 1.9.1 · Qwen4-35B-A3B",
            "UD-Q4_K_M · DFlash2 53–64% acc · 471 pp",
            qwen_splash["novel_mean_tg"],
            "#10B981",
            "+23.4% vs 1070",
        ),
        (
            "GTX 1070 · Qwen4-35B-A3B (3D)",
            "UD-Q4_K_M · dflash+ng · 283 pp @ 4K",
            qwen_1070_novel,
            "#38BDF8",
            "48 GB DDR4 · 44 W",
        ),
        (
            "GTX 1070 · Inkling-2-Mini (3D)",
            f"UD-Q4_K_XL · dspark · {ink_1070_8k_tg:.1f} @ 8K",
            ink_1070_novel,
            "#818CF8",
            "16.4 GB · 34.1 W",
        ),
        (
            "GTX 1070 · Muse-Glimmer-1.5 8GB",
            f"IQ2_XXS_RXS · 32K VRAM · {muse_8gb_c32k_novel:.1f} @ 32K",
            muse_8gb_novel,
            "#F59E0B",
            f"3.2× vs Q4 ({muse_q4_baseline:.2f})",
        ),
        (
            "GTX 1070 · Loyal-6GB (26.9B Dense)",
            f"TQ1_0 · {loyal_32k_vram} MiB @ 32K · 10/10 code",
            loyal_novel,
            "#A78BFA",
            "100% 8 GB VRAM",
        ),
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
        f'<text x="36" y="46" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="23.5" font-weight="700">'
        f'Dec 2026 Showdown: M4 Splash 1.9.1 vs. MoEShift vs. 2016 GTX 1070 (8 GB)</text>\n'
        f'<text x="36" y="72" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="13.2">'
        f'100% honest never-repeated novel prompts (intervals, SQL 7d DAU, asyncio pool) — same 33 GB Qwen4-35B-A3B + dense 8 GB VRAM winners</text>\n'
    )

    # Header pill badge
    parts.append(
        f'<rect x="964" y="24" width="284" height="36" rx="18" fill="{theme["badge_green_bg"]}" stroke="{theme["badge_green_border"]}" stroke-width="1.2"/>\n'
        f'<text x="1106" y="47" text-anchor="middle" fill="{theme["badge_green_text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
        f'M4 24GB · GTX 1070 · 100% Needle</text>\n'
    )

    # ---------------- PANEL A (Left): Qwen4-35B-A3B-UD-Q4_K_M Head-to-Head ----------------
    px, py, pw, ph = 32, 96, 590, 628
    parts.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{px + 20}" y="{py + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="16" font-weight="700">'
        f'A. Same 33 GB Qwen4-35B-A3B (UD-Q4_K_M)</text>\n'
        f'<text x="{px + 20}" y="{py + 50}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="12">'
        f'Splash 1.9.1 + DFlash2 jumps 2.41× over tuned MoEShift alpha.12</text>\n'
    )

    # Legend for Panel A
    parts.append(
        f'<rect x="{px + 20}" y="{py + 66}" width="12" height="12" rx="3" fill="#34D399"/>'
        f'<text x="{px + 38}" y="{py + 76}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.5">Novel 3-Prompt Mean (tok/s)</text>'
        f'<rect x="{px + 235}" y="{py + 66}" width="12" height="12" rx="3" fill="#22D3EE"/>'
        f'<text x="{px + 253}" y="{py + 76}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.5">4K Long-Context Decode (tok/s)</text>\n'
    )

    bar_x = px + 22
    bar_max_w = 420
    scale_a = 32.0
    row_y = py + 114
    row_h = 116

    for tick in (0, 10, 20, 30):
        gx = bar_x + (tick / scale_a) * bar_max_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{py + 94}" x2="{gx:.1f}" y2="{py + ph - 50}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{py + ph - 32}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">{tick}</text>\n'
        )
    parts.append(
        f'<text x="{bar_x + bar_max_w / 2:.1f}" y="{py + ph - 13}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">Decode Throughput (tok/s, higher is better)</text>\n'
    )

    for idx, row in enumerate(panel_a_rows):
        y = row_y + idx * row_h
        if row["highlight"]:
            parts.append(
                f'<rect x="{px + 12}" y="{y - 20}" width="{pw - 24}" height="{row_h - 10}" rx="9" '
                f'fill="#0F2E24" fill-opacity="0.48" stroke="#10B981" stroke-width="1.2"/>\n'
            )

        title_col = "#34D399" if row["highlight"] else theme["text"]
        parts.append(
            f'<text x="{bar_x}" y="{y}" fill="{title_col}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700">{esc(row["label"])}</text>\n'
            f'<text x="{px + pw - 20}" y="{y}" text-anchor="end" fill="{row["badge_col"]}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{esc(row["badge"])}</text>\n'
            f'<text x="{bar_x}" y="{y + 16}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11">{esc(row["sub"])}</text>\n'
            f'<text x="{px + pw - 20}" y="{y + 16}" text-anchor="end" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.8">4K pp: {row["pp"]:.0f} tok/s</text>\n'
        )

        # Novel mean bar
        w1 = max(6.0, (row["novel"] / scale_a) * bar_max_w)
        parts.append(
            f'<rect x="{bar_x}" y="{y + 26}" width="{w1:.1f}" height="21" rx="4" fill="{row["novel_col"]}"/>\n'
            f'<text x="{bar_x + w1 + 8:.1f}" y="{y + 41}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
            f'{row["novel"]:.2f} tok/s novel</text>\n'
        )

        # 4K decode bar
        w2 = max(6.0, (row["lc"] / scale_a) * bar_max_w)
        parts.append(
            f'<rect x="{bar_x}" y="{y + 52}" width="{w2:.1f}" height="19" rx="4" fill="{row["lc_col"]}" fill-opacity="0.9"/>\n'
            f'<text x="{bar_x + w2 + 8:.1f}" y="{y + 66}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="11.5">'
            f'{row["lc"]:.2f} tok/s @ 4K</text>\n'
        )

    # ---------------- PANEL B (Right): All Key Models Across M4 & GTX 1070 ----------------
    rx, ry, rw, rh = 640, 96, 608, 628
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{rx + 20}" y="{ry + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="16" font-weight="700">'
        f'B. Full Lineup: M4 Splash vs. GTX 1070 (Novel Mean)</text>\n'
        f'<text x="{rx + 20}" y="{ry + 50}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.8">'
        f'Includes 100%-RAM Inkling-2-Mini (M4) &amp; 100%-8GB-VRAM 27B–30B dense models</text>\n'
    )

    rbar_x = rx + 22
    rbar_max_w = 435
    scale_b = 48.0
    rrow_y = ry + 88
    rrow_h = 70

    for tick in (0, 10, 20, 30, 40):
        gx = rbar_x + (tick / scale_b) * rbar_max_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{ry + 68}" x2="{gx:.1f}" y2="{ry + rh - 50}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{ry + rh - 32}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="11">{tick}</text>\n'
        )
    parts.append(
        f'<text x="{rbar_x + rbar_max_w / 2:.1f}" y="{ry + rh - 13}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">Honest 3-Prompt Novel Mean Decode (tok/s)</text>\n'
    )

    for idx, (label, sub, val, color, note) in enumerate(panel_b_rows):
        y = rrow_y + idx * rrow_h
        parts.append(
            f'<text x="{rbar_x}" y="{y}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{esc(label)}</text>\n'
            f'<text x="{rx + rw - 20}" y="{y}" text-anchor="end" fill="{color}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">{esc(note)}</text>\n'
        )
        w = max(8.0, (val / scale_b) * rbar_max_w)
        parts.append(
            f'<rect x="{rbar_x}" y="{y + 9}" width="{w:.1f}" height="21" rx="4" fill="{color}"/>\n'
            f'<text x="{rbar_x + w + 8:.1f}" y="{y + 24}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
            f'{val:.2f} tok/s</text>\n'
            f'<text x="{rbar_x}" y="{y + 44}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.8">{esc(sub)}</text>\n'
        )

    # Footer callout
    parts.append(
        f'<rect x="32" y="738" width="{W - 64}" height="52" rx="10" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="50" y="760" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="12.3" font-weight="700">'
        f'Key Takeaway:</text>\n'
        f'<text x="148" y="760" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12.2">'
        f'Splash 1.9.1 + DFlash2 puts a 24 GB M4 Mac mini ahead of a 2016 GTX 1070 on novel Qwen4-35B (27.4 vs 22.2 tok/s, +23.4%) and hits 42.9 tok/s on RAM-resident Inkling.</text>\n'
        f'<text x="50" y="778" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'On the 8 GB GTX 1070 (+48 GB DDR4), MoEs hit 16.4 tok/s (95B) &amp; 28.1 tok/s (Gemma-4 @ 37W); dense 30B Muse-Glimmer (10.2) &amp; 26.9B Loyal-6GB (6.7) fit 100% in VRAM at 32K ctx.</text>\n'
    )

    parts.append("</svg>\n")
    return "".join(parts), W, H


def main() -> int:
    m4_data = json.loads((ROOT / "results/m4_splash_moeshift_bench.json").read_text())
    loyal_data = json.loads((ROOT / "results/loyal_6gb_gtx1070.json").read_text())
    track3_data = json.loads((ROOT / "results/track3_and_muse8gb_eval.json").read_text())
    track3d_data = json.loads((ROOT / "results/track3d_cache_fill_eval.json").read_text())

    svg_str, w, h = build_chart5(m4_data, loyal_data, track3_data, track3d_data, THEMES["dark"])
    out_dir = ROOT / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "chart5_m4_splash_vs_gtx1070.svg"
    png_path = out_dir / "chart5_m4_splash_vs_gtx1070.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    print(f"SVG {svg_path} ({w}x{h})")
    backend = render_pngs([(svg_path, png_path, w, h)], scale=2.0)
    print(f"PNG {png_path} ({w * 2}x{h * 2}) [{backend}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
