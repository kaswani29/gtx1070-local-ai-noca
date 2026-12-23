#!/usr/bin/env python3
"""Generate Chart 7: Full 2016 GTX 1070 Progression through Wave 2 (tandem.cpp v0.7.3)
— Day 1 Baseline -> Track 3D Q4 -> Wave 1 GSQ-RCO -> Wave 2 tandem.cpp v0.7.3.

Reads exact verified numbers directly from results/*.json and renders a crisp
2x Retina dark-mode SVG/PNG to charts/chart7_tandem_v073_records.{svg,png}.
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


def build_chart7(
    w2: dict,
    w1: dict,
    base_ig: dict,
    novel_win: dict,
    m4: dict,
    theme: dict[str, str],
) -> tuple[str, int, int]:
    W, H = 1300, 850

    # --- Exact verified numbers from JSON captures ---
    # Gemma-4-26B-A4B (Heretic)
    g_base = base_ig["results"]["gemma-4-26b-a4b"]["median_tok_per_s"]  # 17.96 warm
    g_t3d = w1["test_c_gemma4_26b_a4b_gsq_rco"]["old_record"]["novel_mean_tg_tok_s"]  # 28.13
    g_w1 = w2["wave1_baseline_comparison"]["arm3_gemma4_iq2s_mtp"]["wave1_record"]["novel_tg"]  # 54.86
    g_w2_obj = w2["wave1_baseline_comparison"]["arm3_gemma4_iq2s_mtp"]["tandem_v073_c4600_ub512"]
    g_w2 = g_w2_obj["novel_tg"]  # 59.82
    g_w2_live = w2["llama_swap_deployment"]["smoke_verified_16k_with_mmproj"]["gemma-4-26b-a4b-tandem"]["tg_tok_s"]  # 60.61
    g_w2_code = g_w2_obj["coding_tg"]  # 62.37
    g_w2_pp = g_w2_obj["lc_8k_pp"]  # 477.63
    g_w2_8k_tg = g_w2_obj["lc_8k_tg"]  # 52.11
    g_w2_warm = g_w2_obj["warm_delta_tg"]  # 50.02
    g_w1_warm = w2["wave1_baseline_comparison"]["arm3_gemma4_iq2s_mtp"]["wave1_record"]["warm_delta_tg"]  # 41.35
    g_w2_vram = g_w2_obj["peak_vram_mib"]  # 7997

    # Qwen4-35B-A3B
    q_arm_e_scores = [r["gen_tok_per_s"] for r in novel_win["arms"]["qwen4_armE_lm_auto_dflash_ngram"]["novel_prompts"]]
    q_arm_e = sum(q_arm_e_scores) / len(q_arm_e_scores)  # 6.46
    q_t3d = w2["wave1_baseline_comparison"]["arm2_qwen4_udq4km"]["wave1_track3d_record"]["novel_tg"]  # 22.24
    q_t3d_pp = w2["wave1_baseline_comparison"]["arm2_qwen4_udq4km"]["wave1_track3d_record"]["lc_8k_pp"]  # 284.39
    q_t3d_tg = w2["wave1_baseline_comparison"]["arm2_qwen4_udq4km"]["wave1_track3d_record"]["lc_8k_tg"]  # 19.41

    q_w1_obj = w2["wave1_baseline_comparison"]["arm1_qwen4_iq3xxs"]["wave1_record"]
    q_w1 = q_w1_obj["novel_tg"]  # 15.53
    q_w1_pp = q_w1_obj["lc_8k_pp"]  # 323.43
    q_w1_tg = q_w1_obj["lc_8k_tg"]  # 24.97

    q_w2_mtp_obj = w2["wave1_baseline_comparison"]["arm1_qwen4_iq3xxs"]["tandem_v073_mtp"]
    q_w2_mtp = q_w2_mtp_obj["novel_tg"]  # 30.62
    q_w2_mtp_pp = q_w2_mtp_obj["lc_8k_pp"]  # 500.68
    q_w2_mtp_tg = q_w2_mtp_obj["lc_8k_tg"]  # 39.63
    q_w2_mtp_code = q_w2_mtp_obj["coding_tg"]  # 41.5
    q_w2_mtp_vram = q_w2_mtp_obj["peak_vram_mib"]  # 7689

    q_w2_df_obj = w2["wave1_baseline_comparison"]["arm1_qwen4_iq3xxs"]["tandem_v073_dflash"]
    q_w2_df = q_w2_df_obj["novel_tg"]  # 32.29
    q_w2_df_pp = q_w2_df_obj["lc_8k_pp"]  # 568.48

    q_w2_q3k_obj = w2["wave1_baseline_comparison"]["arm1_qwen4_iq3xxs"]["tandem_v073_q3kxxs_mtp"]
    q_w2_q3k = q_w2_q3k_obj["novel_tg"]  # 31.42
    q_w2_q3k_pp = q_w2_q3k_obj["lc_8k_pp"]  # 514.49

    q_w2_q4_obj = w2["wave1_baseline_comparison"]["arm2_qwen4_udq4km"]["tandem_v073_mtp"]
    q_w2_q4 = q_w2_q4_obj["novel_tg"]  # 24.20
    q_w2_q4_pp = q_w2_q4_obj["lc_8k_pp"]  # 491.72
    q_w2_q4_tg = q_w2_q4_obj["lc_8k_tg"]  # 22.09
    q_w2_q4_df = w2["wave1_baseline_comparison"]["arm2_qwen4_udq4km"]["tandem_v073_dflash_ub512"]["novel_tg"]  # 29.88

    # Inkling-2-Mini (Looped MoE)
    i_base = base_ig["results"]["inkling-2-mini"]["median_tok_per_s"]  # 8.80 warm
    i_t3d = w1["test_a_inkling2_mini_gsq_rco"]["old_record"]["novel_mean_tg_tok_s"]  # 19.40
    i_w1_obj = w2["wave1_baseline_comparison"]["arm4_inkling2_mini_iq2s_dspark"]["wave1_record"]
    i_w1 = i_w1_obj["novel_tg"]  # 29.83
    i_w1_8k = i_w1_obj["lc_8k_tg"]  # 32.38

    # M4 Splash 1.9.1 reference (Qwen4-35B-A3B UD-Q4_K_M @ 4K)
    m4_q4 = m4["arms"]["splash_191_qwen4_q4_dflash2"]
    m4_4k_pp = m4_q4["long_context"]["prompt_tok_per_s"]  # 470.54
    m4_4k_tg = m4_q4["long_context"]["gen_tok_per_s"]  # 20.76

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
        f'<text x="36" y="45" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="22.5" font-weight="700">'
        f'GTX 1070 Full Progression: Day 1 → Wave 2 (tandem.cpp v0.7.3)</text>\n'
        f'<text x="36" y="70" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12.8">'
        f'2016 Pascal sm_61 (8 GB GDDR5, 0 Tensor Cores) + 48 GB DDR4 · Never-repeated novel decode &amp; 8K needle-in-a-haystack</text>\n'
        f'<rect x="920" y="24" width="348" height="36" rx="18" fill="{theme["badge_green_bg"]}" stroke="{theme["badge_green_border"]}" stroke-width="1.2"/>\n'
        f'<text x="1094" y="47" text-anchor="middle" fill="{theme["badge_green_text"]}" font-family="{FONT_MONO}" font-size="11.8" font-weight="700">'
        f'{g_w2:.1f} tok/s 26B · {q_w2_df_pp:.0f} pp / {q_w2_mtp_tg:.1f} tg 35B</text>\n'
    )

    # ==================== PANEL A (Left): Novel Decode Progression ====================
    px, py, pw, ph = 32, 92, 624, 656
    parts.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{px + 20}" y="{py + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="15.8" font-weight="700">'
        f'A. Full Novel-Prompt Decode Progression (tok/s)</text>\n'
        f'<text x="{px + 20}" y="{py + 49}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.4">'
        f'3 distinct prompts (intervals, SQL 7d DAU, asyncio pool; temp=0, max 256)</text>\n'
    )

    # Legend row
    lx, ly = px + 20, py + 71
    for color, label, off in [
        ("#64748B", "Day 1 / Early*", 0),
        ("#38BDF8", "Track 3D Q4", 112),
        ("#22D3EE", "Wave 1 GSQ-RCO", 216),
        ("#34D399", "Wave 2 tandem v0.7.3", 344),
    ]:
        parts.append(
            f'<rect x="{lx + off}" y="{ly - 9}" width="11" height="11" rx="2.5" fill="{color}"/>'
            f'<text x="{lx + off + 16}" y="{ly}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11">{label}</text>\n'
        )

    label_w = 158
    bar_x = px + 20 + label_w
    bar_max_w = 328
    scale_a = 65.0

    for tick in (0, 15, 30, 45, 60):
        gx = bar_x + (tick / scale_a) * bar_max_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{py + 88}" x2="{gx:.1f}" y2="{py + ph - 52}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{py + ph - 32}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.6">{tick}</text>\n'
        )
    parts.append(
        f'<text x="{bar_x + bar_max_w / 2:.1f}" y="{py + ph - 12}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.6">'
        f'Decode Speed (tok/s, higher is better)  ·  *warm repeat baseline on Day 1</text>\n'
    )

    groups_a = [
        {
            "title": "Gemma-4-26B-A4B (Heretic)",
            "badge": f"{g_w2 / g_base:.2f}× Day 1 · +{(g_w2 / g_w1 - 1) * 100:.1f}% W2",
            "badge_col": "#34D399",
            "highlight": True,
            "bars": [
                ("Day 1 Baseline*", g_base, "#64748B", f"{g_base:.2f}", False),
                ("Track 3D Q4 + MTP", g_t3d, "#38BDF8", f"{g_t3d:.2f}", False),
                ("Wave 1 GSQ-RCO", g_w1, "#22D3EE", f"{g_w1:.2f}", False),
                ("Wave 2 tandem MTP", g_w2, "#34D399", f"{g_w2:.2f} tok/s", True),
            ],
            "note": f"Live llama-swap: {g_w2_live:.2f} · Coding 10/10: {g_w2_code:.2f} · Warm Δ: {g_w2_warm:.2f} (+{(g_w2_warm/g_w1_warm-1)*100:.0f}%) · {g_w2_vram} MiB",
        },
        {
            "title": "Qwen4-35B-A3B (35B MoE)",
            "badge": f"+{(q_w2_mtp / q_w1 - 1) * 100:.1f}% W2 MTP · +{(q_w2_df / q_t3d - 1) * 100:.0f}% T3D",
            "badge_col": "#34D399",
            "highlight": False,
            "bars": [
                ("Early Novel (Arm E)", q_arm_e, "#64748B", f"{q_arm_e:.2f}", False),
                ("Track 3D Q4 + DF", q_t3d, "#38BDF8", f"{q_t3d:.2f}", False),
                ("Wave 1 IQ3_XXS MTP", q_w1, "#22D3EE", f"{q_w1:.2f}", False),
                ("W2 IQ3_XXS + MTP", q_w2_mtp, "#818CF8", f"{q_w2_mtp:.2f} (Q3K: {q_w2_q3k:.1f})", True),
                ("W2 IQ3_XXS + DF", q_w2_df, "#34D399", f"{q_w2_df:.2f} tok/s", True),
            ],
            "note": f"W2 UD-Q4_K_M: {q_w2_q4:.2f} MTP / {q_w2_q4_df:.2f} DF · Coding 10/10: {q_w2_mtp_code:.2f} · {q_w2_mtp_vram} MiB (0 draft VRAM)",
        },
        {
            "title": "Inkling-2-Mini (Looped MoE)",
            "badge": "Kept on Track 3D ✓",
            "badge_col": "#F59E0B",
            "highlight": False,
            "bars": [
                ("Day 1 Baseline*", i_base, "#64748B", f"{i_base:.2f}", False),
                ("Track 3D Q4 + DSp", i_t3d, "#38BDF8", f"{i_t3d:.2f}", False),
                ("Wave 1 GSQ-RCO", i_w1, "#22D3EE", f"{i_w1:.2f} tok/s", True),
            ],
            "note": f"8K decode: {i_w1_8k:.2f} tok/s · tandem v0.7.3 incompatible (IMA / 0/10 code) → kept on /opt/llama-cpp",
            "warn_note": True,
        },
    ]

    cur_y = py + 100
    for grp in groups_a:
        n_bars = len(grp["bars"])
        bar_step = 24
        card_h = 30 + n_bars * bar_step + 24
        if grp["highlight"]:
            parts.append(
                f'<rect x="{px + 12}" y="{cur_y - 10}" width="{pw - 24}" height="{card_h}" rx="9" '
                f'fill="#0F2E24" fill-opacity="0.44" stroke="#10B981" stroke-width="1.2"/>\n'
            )
        else:
            parts.append(
                f'<rect x="{px + 12}" y="{cur_y - 10}" width="{pw - 24}" height="{card_h}" rx="9" '
                f'fill="{theme["panel_alt"]}" fill-opacity="0.45" stroke="{theme["border"]}" stroke-width="0.9"/>\n'
            )
        title_col = "#34D399" if grp["highlight"] else theme["text"]
        parts.append(
            f'<text x="{px + 22}" y="{cur_y + 8}" fill="{title_col}" font-family="{FONT_MONO}" font-size="12.4" font-weight="700">{esc(grp["title"])}</text>\n'
            f'<text x="{px + pw - 22}" y="{cur_y + 8}" text-anchor="end" fill="{grp["badge_col"]}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">{esc(grp["badge"])}</text>\n'
        )
        for bi, (blabel, val, col, vtext, is_top) in enumerate(grp["bars"]):
            by = cur_y + 21 + bi * bar_step
            bw = max(5.0, (val / scale_a) * bar_max_w)
            parts.append(
                f'<text x="{bar_x - 8}" y="{by + 13}" text-anchor="end" '
                f'fill="{theme["text_secondary"] if is_top else theme["text_muted"]}" '
                f'font-family="{FONT_SANS}" font-size="10.8" font-weight="{"600" if is_top else "400"}">{esc(blabel)}</text>\n'
                f'<rect x="{bar_x}" y="{by + 1}" width="{bw:.1f}" height="16.5" rx="3.5" fill="{col}" fill-opacity="{"0.98" if is_top else "0.84"}"/>\n'
                f'<text x="{bar_x + bw + 7:.1f}" y="{by + 13}" '
                f'fill="{theme["text"] if is_top else theme["text_secondary"]}" '
                f'font-family="{FONT_MONO}" font-size="10.6" font-weight="{"700" if is_top else "500"}">{esc(vtext)}</text>\n'
            )
        note_col = "#FBBF24" if grp.get("warn_note") else theme["text_muted"]
        parts.append(
            f'<text x="{px + 22}" y="{cur_y + 21 + n_bars * bar_step + 11}" fill="{note_col}" font-family="{FONT_SANS}" font-size="10.1">{esc(grp["note"])}</text>\n'
        )
        cur_y += card_h + 15

    # ==================== PANEL B (Right): Qwen4-35B 8K Long-Context Leap ====================
    rx, ry, rw, rh = 674, 92, 594, 656
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" fill="{theme["panel"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="{rx + 20}" y="{ry + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="15.8" font-weight="700">'
        f'B. Qwen4-35B-A3B 8K Long-Context Leap</text>\n'
        f'<text x="{rx + 20}" y="{ry + 49}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.4">'
        f'All GTX 1070 arms passed 100% 8K needle + warm KV-delta follow-up (vs M4 Splash 4K ref)</text>\n'
    )

    rb_label_w = 172
    rb_x = rx + 20 + rb_label_w
    rb_w = 296

    # --- Sub-panel B1: 8K Decode (tg) ---
    b1_y0 = ry + 84
    parts.append(
        f'<text x="{rx + 20}" y="{b1_y0}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="13.2" font-weight="700">'
        f'B1. 8K Context Decode (tg, tok/s)</text>\n'
        f'<text x="{rx + rw - 20}" y="{b1_y0}" text-anchor="end" fill="#34D399" font-family="{FONT_MONO}" font-size="11" font-weight="700">'
        f'+{(q_w2_mtp_tg / q_t3d_tg - 1) * 100:.0f}% vs T3D · {q_w2_mtp_tg / m4_4k_tg:.2f}× M4</text>\n'
    )
    scale_b1 = 45.0
    b1_rows = [
        ("Track 3D Q4 + DF", q_t3d_tg, "#64748B", f"{q_t3d_tg:.2f} tg", False),
        ("Wave 1 IQ3_XXS + MTP", q_w1_tg, "#38BDF8", f"{q_w1_tg:.2f} tg", False),
        ("W2 UD-Q4_K_M + MTP", q_w2_q4_tg, "#818CF8", f"{q_w2_q4_tg:.2f} tg", False),
        ("W2 IQ3_XXS + MTP", q_w2_mtp_tg, "#34D399", f"{q_w2_mtp_tg:.2f} tg", True),
    ]
    for tick in (0, 15, 30, 45):
        gx = rb_x + (tick / scale_b1) * rb_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{b1_y0 + 14}" x2="{gx:.1f}" y2="{b1_y0 + 178}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{b1_y0 + 194}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.2">{tick}</text>\n'
        )
    # M4 Splash reference line
    m4_tg_x = rb_x + (m4_4k_tg / scale_b1) * rb_w
    parts.append(
        f'<line x1="{m4_tg_x:.1f}" y1="{b1_y0 + 14}" x2="{m4_tg_x:.1f}" y2="{b1_y0 + 178}" stroke="#F59E0B" stroke-width="1.6" stroke-dasharray="5,4"/>\n'
        f'<text x="{m4_tg_x:.1f}" y="{b1_y0 + 210}" text-anchor="middle" fill="#FBBF24" font-family="{FONT_MONO}" font-size="9.8" font-weight="600">'
        f'M4 Splash 1.9.1 ({m4_4k_tg:.2f} tg @ 4K)</text>\n'
    )

    for idx, (lbl, val, col, vtext, is_top) in enumerate(b1_rows):
        y = b1_y0 + 26 + idx * 38
        bw = max(6.0, (val / scale_b1) * rb_w)
        tx = rb_x + bw + 8
        tw = len(vtext) * 7.1 + 6
        parts.append(
            f'<text x="{rb_x - 10}" y="{y + 15}" text-anchor="end" fill="{theme["text"] if is_top else theme["text_secondary"]}" '
            f'font-family="{FONT_SANS}" font-size="11.2" font-weight="{"700" if is_top else "400"}">{esc(lbl)}</text>\n'
            f'<rect x="{rb_x}" y="{y + 2}" width="{bw:.1f}" height="20" rx="4" fill="{col}" fill-opacity="{"0.98" if is_top else "0.86"}"/>\n'
            f'<rect x="{tx - 3:.1f}" y="{y + 3}" width="{tw:.1f}" height="17" rx="3" fill="{theme["panel"]}" fill-opacity="0.90"/>\n'
            f'<text x="{tx:.1f}" y="{y + 16}" fill="{theme["text"] if is_top else theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="11.2" font-weight="{"700" if is_top else "500"}">{esc(vtext)}</text>\n'
        )

    # Divider
    div_y = b1_y0 + 228
    parts.append(f'<line x1="{rx + 20}" y1="{div_y}" x2="{rx + rw - 20}" y2="{div_y}" stroke="{theme["border"]}" stroke-width="1"/>\n')

    # --- Sub-panel B2: 8K Prefill (pp) ---
    b2_y0 = div_y + 26
    parts.append(
        f'<text x="{rx + 20}" y="{b2_y0}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="13.2" font-weight="700">'
        f'B2. 8K Context Prefill (pp, tok/s)</text>\n'
        f'<text x="{rx + rw - 20}" y="{b2_y0}" text-anchor="end" fill="#34D399" font-family="{FONT_MONO}" font-size="11" font-weight="700">'
        f'+{(q_w2_df_pp / q_t3d_pp - 1) * 100:.0f}% vs T3D · +{(q_w2_df_pp / m4_4k_pp - 1) * 100:.1f}% M4</text>\n'
    )
    scale_b2 = 650.0
    b2_rows = [
        ("Track 3D Q4 + DF", q_t3d_pp, "#64748B", f"{q_t3d_pp:.1f} pp", False),
        ("Wave 1 IQ3_XXS + MTP", q_w1_pp, "#38BDF8", f"{q_w1_pp:.1f} pp", False),
        ("W2 UD-Q4_K_M + MTP", q_w2_q4_pp, "#818CF8", f"{q_w2_q4_pp:.1f} pp", False),
        ("W2 IQ3_XXS + MTP", q_w2_mtp_pp, "#22D3EE", f"{q_w2_mtp_pp:.1f} (Q3K: {q_w2_q3k_pp:.0f})", True),
        ("W2 IQ3_XXS + DF", q_w2_df_pp, "#34D399", f"{q_w2_df_pp:.1f} pp", True),
    ]
    for tick in (0, 150, 300, 450, 600):
        gx = rb_x + (tick / scale_b2) * rb_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{b2_y0 + 14}" x2="{gx:.1f}" y2="{b2_y0 + 216}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{gx:.1f}" y="{b2_y0 + 232}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.2">{tick}</text>\n'
        )
    # M4 Splash reference line
    m4_pp_x = rb_x + (m4_4k_pp / scale_b2) * rb_w
    parts.append(
        f'<line x1="{m4_pp_x:.1f}" y1="{b2_y0 + 14}" x2="{m4_pp_x:.1f}" y2="{b2_y0 + 216}" stroke="#F59E0B" stroke-width="1.6" stroke-dasharray="5,4"/>\n'
        f'<text x="{m4_pp_x - 6:.1f}" y="{b2_y0 + 248}" text-anchor="end" fill="#FBBF24" font-family="{FONT_MONO}" font-size="9.8" font-weight="600">'
        f'M4 Splash 1.9.1 ({m4_4k_pp:.1f} pp @ 4K)</text>\n'
    )

    for idx, (lbl, val, col, vtext, is_top) in enumerate(b2_rows):
        y = b2_y0 + 26 + idx * 38
        bw = max(6.0, (val / scale_b2) * rb_w)
        tx = rb_x + bw + 8
        tw = len(vtext) * 6.8 + 6
        parts.append(
            f'<text x="{rb_x - 10}" y="{y + 15}" text-anchor="end" fill="{theme["text"] if is_top else theme["text_secondary"]}" '
            f'font-family="{FONT_SANS}" font-size="11.2" font-weight="{"700" if is_top else "400"}">{esc(lbl)}</text>\n'
            f'<rect x="{rb_x}" y="{y + 2}" width="{bw:.1f}" height="20" rx="4" fill="{col}" fill-opacity="{"0.98" if is_top else "0.86"}"/>\n'
            f'<rect x="{tx - 3:.1f}" y="{y + 3}" width="{tw:.1f}" height="17" rx="3" fill="{theme["panel"]}" fill-opacity="0.90"/>\n'
            f'<text x="{tx:.1f}" y="{y + 16}" fill="{theme["text"] if is_top else theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="10.6" font-weight="{"700" if is_top else "500"}">{esc(vtext)}</text>\n'
        )

    # Compact Gemma-4 Wave 2 8K note card inside Panel B bottom
    gn_y = b2_y0 + 262
    parts.append(
        f'<rect x="{rx + 20}" y="{gn_y}" width="{rw - 40}" height="38" rx="7" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="0.9"/>\n'
        f'<text x="{rx + 34}" y="{gn_y + 23}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="10.8">'
        f'<tspan fill="#34D399" font-family="{FONT_MONO}" font-weight="700">Gemma-4-26B W2 @ 8K:</tspan> '
        f'{g_w2_pp:.1f} pp · {g_w2_8k_tg:.2f} tg cold · {g_w2_warm:.2f} tg warm Δ (+{(g_w2_warm/g_w1_warm-1)*100:.0f}% vs W1) · 100% needle</text>\n'
    )

    # ==================== FOOTER CALLOUT ====================
    parts.append(
        f'<rect x="32" y="766" width="{W - 64}" height="62" rx="10" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="1"/>\n'
        f'<text x="50" y="791" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="12" font-weight="700">Wave 2 Verdict:</text>\n'
        f'<text x="155" y="791" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.8">'
        f'tandem.cpp v0.7.3 VMM slot lending + embedded Dec 7 MTP doubles Qwen4 35B novel &amp; 8K decode, beating M4 Splash 1.9.1 on 8K pp ({q_w2_df_pp:.0f} vs {m4_4k_pp:.1f}) and tg ({q_w2_mtp_tg:.1f} vs {m4_4k_tg:.2f}).</text>\n'
        f'<text x="50" y="812" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11">'
        f'Honest routing: Inkling-2-Mini stays on /opt/llama-cpp Track 3D (tandem v0.7.3 breaks inkling2_loop); UD-Q4_K_M uses embedded MTP (draft-dflash,ngram-cache OOMs/asserts).</text>\n'
    )

    parts.append("</svg>\n")
    return "".join(parts), W, H


def main() -> int:
    w2 = json.loads((ROOT / "results/tandem_v073_wave2_gtx1070.json").read_text())
    w1 = json.loads((ROOT / "results/gsq_rco_wave1_gtx1070.json").read_text())
    base_ig = json.loads((ROOT / "results/baseline_inkling_gemma4.json").read_text())
    novel_win = json.loads((ROOT / "results/novel_prompt_winner.json").read_text())
    m4 = json.loads((ROOT / "results/m4_splash_moeshift_bench.json").read_text())

    svg_str, w, h = build_chart7(w2, w1, base_ig, novel_win, m4, THEMES["dark"])
    out_dir = ROOT / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "chart7_tandem_v073_records.svg"
    png_path = out_dir / "chart7_tandem_v073_records.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    print(f"SVG {svg_path} ({w}x{h})")
    backend = render_pngs([(svg_path, png_path, w, h)], scale=2.0)
    print(f"PNG {png_path} ({w * 2}x{h * 2}) [{backend}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
