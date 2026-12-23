#!/usr/bin/env python3
"""Generate Chart 6: Wave 1 ISTA-DASLab GSQ-RCO Mixed-Precision Breakthrough
on 2016 GTX 1070 (8 GB) — Baseline -> Track 3D Q4 -> Track 3D + GSQ-RCO.

Reads benchmark JSONs from results/ and renders a crisp 2x Retina dark-mode
PNG/SVG matching charts 1-5 into charts/chart6_gsq_rco_breakthrough.{svg,png}.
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


def build_chart6(
    wave1: dict,
    base_qg: dict,
    base_ig: dict,
    opt_all5: dict,
    novel_win: dict,
    theme: dict[str, str],
) -> tuple[str, int, int]:
    W, H = 1280, 820

    # --- Pull exact verified metrics from JSON captures ---
    gemma_base = base_ig["results"]["gemma-4-26b-a4b"]["median_tok_per_s"]  # 17.96 warm
    gemma_q4_novel = wave1["test_c_gemma4_26b_a4b_gsq_rco"]["old_record"]["novel_mean_tg_tok_s"]  # 28.13
    gemma_c4 = wave1["test_c_gemma4_26b_a4b_gsq_rco"]["arms"]["C4_gemma4_iq2s_cache4800_mtp"]
    gemma_gsq_novel = gemma_c4["novel_mean_tg_tok_s"]  # 54.86
    gemma_gsq_8k_pp = gemma_c4["needle_8k"]["pp_tok_s"]  # 443.76
    gemma_gsq_8k_tg = gemma_c4["needle_8k"]["tg_tok_s"]  # 52.93
    gemma_gsq_8k_acc = gemma_c4["needle_8k"]["accept_pct"]  # 89.1
    gemma_q4_8k_pp = novel_win["arms"]["gemma4_ncmoe20_lm_none_mtp"]["long_context"]["cold_prefill"]["prompt_tok_per_s"]  # 327.94
    gemma_q4_8k_tg = novel_win["arms"]["gemma4_ncmoe20_lm_none_mtp"]["long_context"]["cold_prefill"]["gen_tok_per_s"]  # 23.91

    ink_base = base_ig["results"]["inkling-2-mini"]["median_tok_per_s"]  # 8.80 warm
    ink_q4_novel = wave1["test_a_inkling2_mini_gsq_rco"]["old_record"]["novel_mean_tg_tok_s"]  # 19.40
    ink_q4_8k_tg = wave1["test_a_inkling2_mini_gsq_rco"]["old_record"]["lc_8k_tg_tok_s"]  # 21.83
    ink_q4_10k_pp = novel_win["arms"]["inkling_cache3600_lm_auto_dspark"]["long_context"]["cold_prefill"]["prompt_tok_per_s"]  # 148.01
    ink_a6 = wave1["test_a_inkling2_mini_gsq_rco"]["arms"]["A6_inkling_iq2s_cache5400_dspark_run1"]
    ink_a6b = wave1["test_a_inkling2_mini_gsq_rco"]["arms"]["A6b_inkling_iq2s_cache5400_dspark_verified"]
    ink_gsq_novel = ink_a6["novel_mean_tg_tok_s"]  # 29.83
    ink_gsq_novel_r2 = ink_a6b["novel_mean_tg_tok_s"]  # 28.57
    ink_gsq_8k_pp = ink_a6["needle_8k"]["pp_tok_s"]  # 246.15
    ink_gsq_8k_tg = ink_a6["needle_8k"]["tg_tok_s"]  # 32.38

    qwen_base = base_qg["results"]["qwen4-35b-a3b"]["median_tok_per_s"]  # 20.36 warm
    qwen_q4_novel = wave1["test_b_qwen4_35b_a3b_gsq_rco"]["old_record"]["novel_mean_tg_tok_s"]  # 22.24
    qwen_q4_8k_pp = wave1["test_b_qwen4_35b_a3b_gsq_rco"]["old_record"]["lc_8k_pp_tok_s"]  # 284.39
    qwen_q4_8k_tg = wave1["test_b_qwen4_35b_a3b_gsq_rco"]["old_record"]["lc_8k_tg_tok_s"]  # 19.41
    qwen_b2 = wave1["test_b_qwen4_35b_a3b_gsq_rco"]["arms"]["B2_qwen4_q3kxxs_dflash_c4600"]
    qwen_b3 = wave1["test_b_qwen4_35b_a3b_gsq_rco"]["arms"]["B3_qwen4_iq3xxs_mtp_c4600"]
    qwen_b4 = wave1["test_b_qwen4_35b_a3b_gsq_rco"]["arms"]["B4_qwen4_iq3xxs_dflash_c4600"]
    qwen_gsq_novel = qwen_b4["novel_mean_tg_tok_s"]  # 17.02
    qwen_gsq_8k_tg = qwen_b3["needle_8k"]["tg_tok_s"]  # 24.97
    qwen_gsq_8k_pp_mtp = qwen_b3["needle_8k"]["pp_tok_s"]  # 323.43
    qwen_gsq_8k_pp_df = qwen_b2["needle_8k"]["pp_tok_s"]  # 397.07
    qwen_gsq_vram = qwen_b3["peak_vram_mib"]  # 7195

    muse_base = base_qg["results"]["muse-glimmer-1.5-30b"]["median_tok_per_s"]  # 2.33 warm
    muse_opt_q4 = opt_all5["results"]["muse-glimmer-1.5-30b"]["median_tok_per_s"]  # 3.17 warm
    muse_rco_solo = wave1["test_d_muse_glimmer_1_5_dflash2"]["old_record"]["novel_mean_tg_tok_s"]  # 10.16
    muse_dflash2 = wave1["test_d_muse_glimmer_1_5_dflash2"]["arms"]["D4_glimmer_dflash2_600m_vocabpatch_ngl99_q4v"]["novel_mean_tg_tok_s"]  # 10.07

    # Panel A: Novel-Prompt Decode Progression
    panel_a_groups = [
        {
            "title": "Gemma-4-26B-A4B (Heretic)",
            "badge": f"+{(gemma_gsq_novel / gemma_q4_novel - 1) * 100:.1f}% vs Q4",
            "badge_col": "#34D399",
            "highlight": True,
            "bars": [
                ("Baseline*", gemma_base, "#64748B", f"{gemma_base:.2f}"),
                ("Q4_K_M + MTP", gemma_q4_novel, "#38BDF8", f"{gemma_q4_novel:.2f}"),
                ("GSQ-RCO IQ2_S + MTP", gemma_gsq_novel, "#34D399", f"{gemma_gsq_novel:.2f} tok/s"),
            ],
            "note": f"cache 4800 · 8K: {gemma_gsq_8k_tg:.1f} tg ({gemma_gsq_8k_acc:.1f}% acc) · 10/10 code",
        },
        {
            "title": "Inkling-2-Mini (Looped MoE)",
            "badge": f"+{(ink_gsq_novel / ink_q4_novel - 1) * 100:.0f}% vs Q4",
            "badge_col": "#22D3EE",
            "highlight": False,
            "bars": [
                ("Baseline*", ink_base, "#64748B", f"{ink_base:.2f}"),
                ("Track 3D Q4 + DSpark", ink_q4_novel, "#38BDF8", f"{ink_q4_novel:.2f}"),
                ("GSQ-RCO IQ2_S + DSpark", ink_gsq_novel, "#22D3EE", f"{ink_gsq_novel:.2f} tok/s"),
            ],
            "note": f"run 2: {ink_gsq_novel_r2:.2f} (+{(ink_gsq_novel_r2/ink_q4_novel-1)*100:.0f}%) · cache 5400 · 10/10 code",
        },
        {
            "title": "Qwen4-35B-A3B (Short Novel)",
            "badge": "Q4 wins short novel",
            "badge_col": "#F59E0B",
            "highlight": False,
            "bars": [
                ("Baseline*", qwen_base, "#64748B", f"{qwen_base:.2f}"),
                ("Track 3D Q4 + DFlash", qwen_q4_novel, "#38BDF8", f"{qwen_q4_novel:.2f} tok/s"),
                ("GSQ-RCO IQ3_XXS + DF", qwen_gsq_novel, "#F59E0B", f"{qwen_gsq_novel:.2f}"),
            ],
            "note": f"Q4_K DP4A leads short novel; GSQ-RCO wins 8K (panel B →)",
        },
        {
            "title": "Muse-Glimmer-1.5 (30B Dense)",
            "badge": f"{muse_rco_solo / muse_opt_q4:.1f}× vs Q4",
            "badge_col": "#A78BFA",
            "highlight": False,
            "bars": [
                ("Baseline Q4*", muse_base, "#64748B", f"{muse_base:.2f}"),
                ("Q4 + DFlash*", muse_opt_q4, "#38BDF8", f"{muse_opt_q4:.2f}"),
                ("RCO 8GB Solo (ngl 99)", muse_rco_solo, "#A78BFA", f"{muse_rco_solo:.2f} tok/s"),
            ],
            "note": f"DFlash2-600M broke even ({muse_dflash2:.2f} tok/s, -0.9% — no buffer VRAM)",
        },
    ]

    # Panel B1: 8K Long-Context Decode (tg, tok/s)
    b1_rows = [
        (
            "Gemma-4-26B-A4B",
            "IQ2_S + MTP · 89.1% acc",
            gemma_q4_8k_tg,
            gemma_gsq_8k_tg,
            "#34D399",
            f"+{(gemma_gsq_8k_tg / gemma_q4_8k_tg - 1) * 100:.0f}%",
        ),
        (
            "Inkling-2-Mini",
            "IQ2_S + DSpark · 70.9% acc",
            ink_q4_8k_tg,
            ink_gsq_8k_tg,
            "#22D3EE",
            f"+{(ink_gsq_8k_tg / ink_q4_8k_tg - 1) * 100:.1f}%",
        ),
        (
            "Qwen4-35B-A3B",
            f"IQ3_XXS + MTP · {qwen_gsq_vram} MiB",
            qwen_q4_8k_tg,
            qwen_gsq_8k_tg,
            "#818CF8",
            f"+{(qwen_gsq_8k_tg / qwen_q4_8k_tg - 1) * 100:.1f}%",
        ),
    ]

    # Panel B2: 8K Long-Context Prefill (pp, tok/s)
    b2_rows = [
        (
            "Gemma-4-26B-A4B",
            "IQ2_S + MTP (7.5K ctx)",
            gemma_q4_8k_pp,
            gemma_gsq_8k_pp,
            "#34D399",
            f"+{(gemma_gsq_8k_pp / gemma_q4_8k_pp - 1) * 100:.1f}%",
        ),
        (
            "Qwen4-35B-A3B",
            f"Q3_K_XXS + DFlash (MTP: {qwen_gsq_8k_pp_mtp:.0f})",
            qwen_q4_8k_pp,
            qwen_gsq_8k_pp_df,
            "#F59E0B",
            f"+{(qwen_gsq_8k_pp_df / qwen_q4_8k_pp - 1) * 100:.1f}%",
        ),
        (
            "Inkling-2-Mini",
            "IQ2_S + DSpark (vs 10K Q4)",
            ink_q4_10k_pp,
            ink_gsq_8k_pp,
            "#22D3EE",
            f"+{(ink_gsq_8k_pp / ink_q4_10k_pp - 1) * 100:.0f}%",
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
        f'<text x="36" y="46" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="23" font-weight="700">'
        f'Wave 1: GSQ-RCO Mixed-Precision Breakthrough on 2016 GTX 1070 (8 GB)</text>\n'
        f'<text x="36" y="72" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="13">'
        f'Baseline → Track 3D Q4 → Track 3D + ISTA-DASLab GSQ-RCO + Dec 7 MTP / DSpark (sm_61, never-repeated novel &amp; 8K needle)</text>\n'
    )

    # Header badge pill
    parts.append(
        f'<rect x="944" y="24" width="304" height="36" rx="18" fill="{theme["badge_green_bg"]}" stroke="{theme["badge_green_border"]}" stroke-width="1.2"/>\n'
        f'<text x="1096" y="47" text-anchor="middle" fill="{theme["badge_green_text"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
        f'54.86 tok/s Peak · 100% 8K Needle</text>\n'
    )

    # ==================== PANEL A (Left) ====================
    px, py, pw, ph = 32, 96, 616, 634
    parts.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{px + 20}" y="{py + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="16" font-weight="700">'
        f'A. Decode Progression: Baseline → Track 3D Q4 → GSQ-RCO</text>\n'
        f'<text x="{px + 20}" y="{py + 50}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.8">'
        f'3 distinct novel prompts (intervals, SQL 7d DAU, asyncio pool; temp=0, max 256)</text>\n'
    )

    # Legend
    lx = px + 20
    ly = py + 72
    for color, text, offset in [
        ("#64748B", "Baseline*", 0),
        ("#38BDF8", "Track 3D Q4", 104),
        ("#34D399", "GSQ-RCO / RCO 8GB", 224),
    ]:
        parts.append(
            f'<rect x="{lx + offset}" y="{ly - 9}" width="11" height="11" rx="2.5" fill="{color}"/>'
            f'<text x="{lx + offset + 16}" y="{ly}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.2">{text}</text>\n'
        )

    label_w = 166
    bar_x = px + 20 + label_w
    bar_max_w = 326
    scale_a = 60.0

    for tick in (0, 15, 30, 45, 60):
        gx = bar_x + (tick / scale_a) * bar_max_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{py + 88}" x2="{gx:.1f}" y2="{py + ph - 50}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{py + ph - 32}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.8">{tick}</text>\n'
        )
    parts.append(
        f'<text x="{bar_x + bar_max_w / 2:.1f}" y="{py + ph - 14}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.8">'
        f'Decode Speed (tok/s, higher is better)  ·  *as-is / Round 1 warm baseline</text>\n'
    )

    gy_start = py + 106
    group_step = 122

    for idx, grp in enumerate(panel_a_groups):
        y = gy_start + idx * group_step
        if grp["highlight"]:
            parts.append(
                f'<rect x="{px + 12}" y="{y - 14}" width="{pw - 24}" height="{group_step - 10}" rx="9" '
                f'fill="#0F2E24" fill-opacity="0.46" stroke="#10B981" stroke-width="1.2"/>\n'
            )
        title_col = "#34D399" if grp["highlight"] else theme["text"]
        parts.append(
            f'<text x="{px + 20}" y="{y + 4}" fill="{title_col}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700">{esc(grp["title"])}</text>\n'
            f'<text x="{px + pw - 20}" y="{y + 4}" text-anchor="end" fill="{grp["badge_col"]}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{esc(grp["badge"])}</text>\n'
        )
        for bi, (blabel, val, col, vtext) in enumerate(grp["bars"]):
            by = y + 17 + bi * 22
            bw = max(5.0, (val / scale_a) * bar_max_w)
            is_top = bi == 2
            parts.append(
                f'<text x="{bar_x - 8}" y="{by + 12}" text-anchor="end" fill="{theme["text_secondary"] if is_top else theme["text_muted"]}" '
                f'font-family="{FONT_SANS}" font-size="10.8" font-weight="{"600" if is_top else "400"}">{esc(blabel)}</text>\n'
                f'<rect x="{bar_x}" y="{by + 1}" width="{bw:.1f}" height="16" rx="3.5" fill="{col}" fill-opacity="{"0.98" if is_top else "0.86"}"/>\n'
                f'<text x="{bar_x + bw + 7:.1f}" y="{by + 13}" fill="{theme["text"] if is_top else theme["text_secondary"]}" '
                f'font-family="{FONT_MONO}" font-size="11" font-weight="{"700" if is_top else "500"}">{esc(vtext)}</text>\n'
            )
        parts.append(
            f'<text x="{px + 20}" y="{y + 92}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.5">{esc(grp["note"])}</text>\n'
        )

    # ==================== PANEL B (Right) ====================
    rx, ry, rw, rh = 666, 96, 582, 634
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{rx + 20}" y="{ry + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="16" font-weight="700">'
        f'B. 8K Long-Context Wins (Q4 → GSQ-RCO)</text>\n'
        f'<text x="{rx + 20}" y="{ry + 50}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.8">'
        f'All arms passed 100% needle-in-a-haystack + warm KV-delta follow-up</text>\n'
    )

    # Legend for Panel B
    parts.append(
        f'<rect x="{rx + 20}" y="{ry + 63}" width="11" height="11" rx="2.5" fill="#475569"/>'
        f'<text x="{rx + 36}" y="{ry + 72}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.2">Prior Q4 Record</text>'
        f'<rect x="{rx + 152}" y="{ry + 63}" width="11" height="11" rx="2.5" fill="#34D399"/>'
        f'<text x="{rx + 168}" y="{ry + 72}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.2">GSQ-RCO Winner (Wave 1)</text>\n'
    )

    # --- Sub-panel B1: 8K Decode (tg) ---
    b1_y0 = ry + 100
    parts.append(
        f'<text x="{rx + 20}" y="{b1_y0}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="13.2" font-weight="700">'
        f'B1. 8K Context Decode (tg, tok/s)</text>\n'
    )
    rb_x = rx + 20
    rb_w = 438
    scale_b1 = 60.0
    for tick in (0, 20, 40, 60):
        gx = rb_x + (tick / scale_b1) * rb_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{b1_y0 + 12}" x2="{gx:.1f}" y2="{b1_y0 + 216}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{b1_y0 + 230}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.2">{tick}</text>\n'
        )

    for idx, (mname, sub, old_v, new_v, col, gain) in enumerate(b1_rows):
        y = b1_y0 + 24 + idx * 66
        parts.append(
            f'<text x="{rb_x}" y="{y + 2}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="11.8" font-weight="700">{esc(mname)}'
            f'<tspan fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.2" font-weight="400">  ·  {esc(sub)}</tspan></text>\n'
            f'<text x="{rx + rw - 20}" y="{y + 2}" text-anchor="end" fill="{col}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{esc(gain)}</text>\n'
        )
        wo = max(6.0, (old_v / scale_b1) * rb_w)
        wn = max(6.0, (new_v / scale_b1) * rb_w)
        parts.append(
            f'<rect x="{rb_x}" y="{y + 10}" width="{wo:.1f}" height="15" rx="3" fill="#475569"/>\n'
            f'<text x="{rb_x + wo + 7:.1f}" y="{y + 21}" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.5">{old_v:.2f} (Q4)</text>\n'
            f'<rect x="{rb_x}" y="{y + 29}" width="{wn:.1f}" height="17" rx="3.5" fill="{col}"/>\n'
            f'<text x="{rb_x + wn + 7:.1f}" y="{y + 42}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700">{new_v:.2f} tok/s</text>\n'
        )

    # Divider line between B1 and B2
    div_y = b1_y0 + 250
    parts.append(f'<line x1="{rx + 20}" y1="{div_y}" x2="{rx + rw - 20}" y2="{div_y}" stroke="{theme["border"]}" stroke-width="1"/>\n')

    # --- Sub-panel B2: 8K Prefill (pp) ---
    b2_y0 = div_y + 26
    parts.append(
        f'<text x="{rx + 20}" y="{b2_y0}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="13.2" font-weight="700">'
        f'B2. 8K Context Prefill (pp, tok/s)</text>\n'
    )
    scale_b2 = 500.0
    for tick in (0, 125, 250, 375, 500):
        gx = rb_x + (tick / scale_b2) * rb_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{b2_y0 + 12}" x2="{gx:.1f}" y2="{b2_y0 + 216}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{b2_y0 + 230}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.2">{tick}</text>\n'
        )

    for idx, (mname, sub, old_v, new_v, col, gain) in enumerate(b2_rows):
        y = b2_y0 + 24 + idx * 66
        parts.append(
            f'<text x="{rb_x}" y="{y + 2}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="11.8" font-weight="700">{esc(mname)}'
            f'<tspan fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.2" font-weight="400">  ·  {esc(sub)}</tspan></text>\n'
            f'<text x="{rx + rw - 20}" y="{y + 2}" text-anchor="end" fill="{col}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{esc(gain)}</text>\n'
        )
        wo = max(6.0, (old_v / scale_b2) * rb_w)
        wn = max(6.0, (new_v / scale_b2) * rb_w)
        parts.append(
            f'<rect x="{rb_x}" y="{y + 10}" width="{wo:.1f}" height="15" rx="3" fill="#475569"/>\n'
            f'<text x="{rb_x + wo + 7:.1f}" y="{y + 21}" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.5">{old_v:.1f} (Q4)</text>\n'
            f'<rect x="{rb_x}" y="{y + 29}" width="{wn:.1f}" height="17" rx="3.5" fill="{col}"/>\n'
            f'<text x="{rb_x + wn + 7:.1f}" y="{y + 42}" fill="{theme["text"]}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700">{new_v:.1f} pp</text>\n'
        )

    # ==================== FOOTER CALLOUT ====================
    parts.append(
        f'<rect x="32" y="746" width="{W - 64}" height="56" rx="10" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="50" y="769" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="12.2" font-weight="700">Wave 1 Verdict:</text>\n'
        f'<text x="155" y="769" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12">'
        f'GSQ-RCO pushes a 2016 GTX 1070 to 54.86 tok/s novel on Gemma-4-26B (+95%), 29.83 / 32.38 @ 8K on Inkling-2-Mini (+48%), and 397 pp / 25.0 tg @ 8K on Qwen4-35B (7.2 GB VRAM).</text>\n'
        f'<text x="50" y="788" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.2">'
        f'Honest caveats: Qwen4 UD-Q4_K_M still wins short novel (22.2 vs 17.0); Gemma-4 greedy temp=0 loops in thinking (use enable_thinking=false); Muse-Glimmer DFlash2 breaks even (10.07 vs 10.16 solo).</text>\n'
    )

    parts.append("</svg>\n")
    return "".join(parts), W, H


def main() -> int:
    wave1 = json.loads((ROOT / "results/gsq_rco_wave1_gtx1070.json").read_text())
    base_qg = json.loads((ROOT / "results/baseline_qwen4_glimmer.json").read_text())
    base_ig = json.loads((ROOT / "results/baseline_inkling_gemma4.json").read_text())
    opt_all5 = json.loads((ROOT / "results/optimized_all5.json").read_text())
    novel_win = json.loads((ROOT / "results/novel_prompt_winner.json").read_text())

    svg_str, w, h = build_chart6(wave1, base_qg, base_ig, opt_all5, novel_win, THEMES["dark"])
    out_dir = ROOT / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "chart6_gsq_rco_breakthrough.svg"
    png_path = out_dir / "chart6_gsq_rco_breakthrough.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    print(f"SVG {svg_path} ({w}x{h})")
    backend = render_pngs([(svg_path, png_path, w, h)], scale=2.0)
    print(f"PNG {png_path} ({w * 2}x{h * 2}) [{backend}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
