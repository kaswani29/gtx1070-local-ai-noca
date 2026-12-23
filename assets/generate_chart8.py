#!/usr/bin/env python3
"""Generate Chart 8: 3 Engines Head-to-Head on a 2016 GTX 1070 (8 GB)
— Custom Track 3D llama.cpp vs tandem.cpp v0.7.3 vs PolyStrata strata-poly v0.1.66 (sm_61).

Reads exact verified numbers directly from results/*.json and renders a crisp
2x Retina dark-mode SVG/PNG to charts/chart8_four_engine_showdown.{svg,png}.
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


def build_chart8(
    w3: dict,
    w2: dict,
    m4: dict,
    theme: dict[str, str],
) -> tuple[str, int, int]:
    W, H = 1300, 896

    # --- Colors per engine ---
    C_T3D = "#38BDF8"    # Sky blue: Custom Track 3D llama.cpp
    C_TAND = "#34D399"   # Emerald: tandem.cpp v0.7.3
    C_POLY = "#A78BFA"   # Violet: PolyStrata strata-poly v0.1.66
    C_WARN = "#F59E0B"   # Amber: Cold-HDD PLE footgun / M4 ref
    C_BAD = "#F87171"    # Coral red: Broken / incompatible

    # --- Exact verified numbers from JSON captures ---
    # Gemma-4-26B-A4B (IQ2_S + MTP)
    g_t3d = w2["wave1_baseline_comparison"]["arm3_gemma4_iq2s_mtp"]["wave1_record"]["novel_tg"]  # 54.86
    g_tand_obj = w2["wave1_baseline_comparison"]["arm3_gemma4_iq2s_mtp"]["tandem_v073_c4600_ub512"]
    g_tand = g_tand_obj["novel_tg"]  # 59.82
    g_tand_live = w2["llama_swap_deployment"]["smoke_verified_16k_with_mmproj"]["gemma-4-26b-a4b-tandem"]["tg_tok_s"]  # 60.61
    g_tand_pp = g_tand_obj["lc_8k_pp"]  # 477.63
    g_tand_8k = g_tand_obj["lc_8k_tg"]  # 52.11
    g_poly_obj = w3["wave2_baseline_comparison"]["arm2_gemma4_iq2s"]["polystrata_sm61_fp16_kv"]
    g_poly = g_poly_obj["novel_tg_f32_0"]  # 21.97
    g_poly_pp = g_poly_obj["lc_8k_pp"]  # 311.7
    g_poly_8k = g_poly_obj["lc_8k_tg"]  # 19.0

    # Qwen4-35B-A3B (IQ3_XXS novel + 8K)
    q_w1 = w2["wave1_baseline_comparison"]["arm1_qwen4_iq3xxs"]["wave1_record"]
    q_t3d_novel = q_w1["novel_tg"]  # 15.53
    q_t3d_pp = q_w1["lc_8k_pp"]  # 323.43
    q_t3d_8k = q_w1["lc_8k_tg"]  # 24.97
    q_t3d_q4 = w2["wave1_baseline_comparison"]["arm2_qwen4_udq4km"]["wave1_track3d_record"]["novel_tg"]  # 22.24

    q_tand_mtp = w2["wave1_baseline_comparison"]["arm1_qwen4_iq3xxs"]["tandem_v073_mtp"]
    q_tand_df = w2["wave1_baseline_comparison"]["arm1_qwen4_iq3xxs"]["tandem_v073_dflash"]
    q_tand_q4_df = w2["wave1_baseline_comparison"]["arm2_qwen4_udq4km"]["tandem_v073_dflash_ub512"]["novel_tg"]  # 29.88

    q_poly_clean = w3["wave2_baseline_comparison"]["arm1_qwen4_iq3xxs"]["polystrata_sm61_clean_ple100_f32_0"]
    q_poly_f321 = w3["wave2_baseline_comparison"]["arm1_qwen4_iq3xxs"]["polystrata_sm61_clean_ple100_f32_1"]
    q_poly_cold = w3["wave2_baseline_comparison"]["arm1_qwen4_iq3xxs"]["polystrata_sm61_cold_hdd_ple"]
    q_poly_q4 = w3["wave2_baseline_comparison"]["arm1d_qwen4_udq4km"]["polystrata_sm61"]["novel_tg"]  # 6.50
    q_poly_novel = q_poly_clean["novel_tg"]  # 46.03
    q_poly_lo, q_poly_hi = q_poly_clean["novel_range"]  # 40.9, 52.0
    q_poly_pp = q_poly_clean["lc_8k_pp"]  # 257.9
    q_poly_8k_f0 = q_poly_clean["lc_8k_tg"]  # 30.5
    q_poly_8k_f1 = q_poly_f321["lc_8k_tg"]  # 32.6
    q_poly_code = float(q_poly_clean["coding_tg"])  # 39.0
    q_poly_vram = int(q_poly_clean["peak_vram_mib"])  # 7916
    q_poly_cold_tg = q_poly_cold["novel_tg"]  # 11.77

    # Inkling-2-Mini (IQ2_S looped MoE)
    i_t3d_obj = w3["wave2_baseline_comparison"]["arm3_inkling2_mini_iq2s"]["best_previous_engine"]
    i_t3d = i_t3d_obj["novel_tg"]  # 29.83
    i_t3d_8k = i_t3d_obj["lc_8k_tg"]  # 32.38
    i_poly_ds = w3["wave2_baseline_comparison"]["arm3_inkling2_mini_iq2s"]["polystrata_sm61_dspark"]["novel_tg_f32_0"]  # 7.63
    i_poly_solo = w3["wave2_baseline_comparison"]["arm3_inkling2_mini_iq2s"]["polystrata_sm61_nodraft"]["novel_tg"]  # 10.13

    # M4 Splash reference
    m4_4k_pp = m4["arms"]["splash_191_qwen4_q4_dflash2"]["long_context"]["prompt_tok_per_s"]  # 470.54

    # Other production models for footer routing bar
    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f'<defs>\n'
        f'  <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">'
        f'    <stop offset="0%" stop-color="#0D1117"/><stop offset="100%" stop-color="#111827"/>'
        f'  </linearGradient>\n'
        f'  <pattern id="hatchWarn" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        f'    <rect width="8" height="8" fill="#78350F" fill-opacity="0.55"/>'
        f'    <line x1="0" y1="0" x2="0" y2="8" stroke="#F59E0B" stroke-width="2.2" stroke-opacity="0.65"/>'
        f'  </pattern>\n'
        f'</defs>\n'
        f'<rect width="{W}" height="{H}" rx="16" fill="url(#bgGrad)" stroke="{theme["border"]}" stroke-width="1.5"/>\n'
    )

    # ==================== HEADER ====================
    parts.append(
        f'<text x="34" y="44" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="22.5" font-weight="700">'
        f'3 Engines Head-to-Head on a 2016 GTX 1070 (8 GB)</text>\n'
        f'<text x="34" y="69" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12.6">'
        f'Pascal sm_61 (0 Tensor Cores) + 48 GB DDR4 · Never-repeated novel prompts (temp=0) · No single engine wins everything</text>\n'
        f'<rect x="916" y="23" width="350" height="36" rx="18" fill="#1E1B4B" stroke="#7C3AED" stroke-width="1.3"/>\n'
        f'<text x="1091" y="46" text-anchor="middle" fill="#DDD6FE" font-family="{FONT_MONO}" font-size="11.8" font-weight="700">'
        f'{q_poly_novel:.1f} tok/s 35B · {g_tand:.1f} tok/s 26B</text>\n'
    )

    # Legend bar
    ly = 96
    legend_items = [
        (C_T3D, "Custom Track 3D llama.cpp (/opt/llama-cpp)", 34),
        (C_TAND, "tandem.cpp v0.7.3 (/opt/tandem-cpp)", 358),
        (C_POLY, "PolyStrata strata-poly v0.1.66 (/opt/polystrata)", 652),
        (C_WARN, "Cold-HDD PLE footgun / M4 ref", 1002),
    ]
    for col, txt, lx in legend_items:
        parts.append(
            f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="3" fill="{col}"/>'
            f'<text x="{lx + 18}" y="{ly}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.6" font-weight="500">{esc(txt)}</text>\n'
        )

    def draw_card(x: int, y: int, w: int, h: int, title: str, subtitle: str, badge: str, badge_bg: str, badge_border: str, badge_fg: str, glow_border: str | None = None) -> None:
        bcol = glow_border or theme["border"]
        bw = "1.2" if glow_border else "1"
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{theme["panel"]}" stroke="{bcol}" stroke-width="{bw}"/>\n'
            f'<text x="{x + 20}" y="{y + 30}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="15.4" font-weight="700">{esc(title)}</text>\n'
            f'<text x="{x + 20}" y="{y + 49}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.1">{esc(subtitle)}</text>\n'
        )
        pill_w = max(130, len(badge) * 7.6 + 22)
        px_pill = x + w - 18 - pill_w
        parts.append(
            f'<rect x="{px_pill:.1f}" y="{y + 15}" width="{pill_w:.1f}" height="24" rx="12" '
            f'fill="{badge_bg}" stroke="{badge_border}" stroke-width="1"/>\n'
            f'<text x="{px_pill + pill_w / 2:.1f}" y="{y + 31}" text-anchor="middle" '
            f'fill="{badge_fg}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">{esc(badge)}</text>\n'
        )

    def draw_bar_row(bar_x: float, bar_max_w: float, scale: float, y: float, label: str, val: float, color: str, vtext: str, is_win: bool = False, bar_h: float = 22.0, hatched: bool = False, dim: bool = False) -> None:
        bw = max(5.0, (val / scale) * bar_max_w)
        fill = "url(#hatchWarn)" if hatched else color
        stroke = f'stroke="{C_WARN}" stroke-width="1.2"' if hatched else ""
        op = "0.55" if dim else ("0.98" if is_win else "0.86")
        lbl_col = theme["text"] if is_win else (theme["text_muted"] if dim else theme["text_secondary"])
        parts.append(
            f'<text x="{bar_x - 10}" y="{y + bar_h * 0.72:.1f}" text-anchor="end" fill="{lbl_col}" '
            f'font-family="{FONT_SANS}" font-size="11.3" font-weight="{"700" if is_win else "400"}">{esc(label)}</text>\n'
            f'<rect x="{bar_x}" y="{y:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="4" fill="{fill}" fill-opacity="{op}" {stroke}/>\n'
        )
        tx = bar_x + bw + 8
        tw = len(vtext) * 6.8 + 8
        parts.append(
            f'<rect x="{tx - 3:.1f}" y="{y + 2:.1f}" width="{tw:.1f}" height="{bar_h - 4:.1f}" rx="3" fill="{theme["panel"]}" fill-opacity="0.92"/>\n'
            f'<text x="{tx:.1f}" y="{y + bar_h * 0.72:.1f}" fill="{color if (is_win and not hatched) else theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="11.0" font-weight="{"700" if is_win else "500"}">{esc(vtext)}</text>\n'
        )

    # Grid geometry: 2x2 cards
    col_w = 608
    row_h = 304
    gx1, gx2 = 34, 658
    gy1, gy2 = 116, 438

    # ==================== PANEL A: Gemma-4-26B-A4B (Top-Left) ====================
    draw_card(
        gx1, gy1, col_w, row_h,
        "A. Gemma-4-26B-A4B (IQ2_S + MTP)",
        "Novel mean decode (tok/s) · 3 distinct prompts, temp=0, max 256",
        "CROWN: tandem.cpp",
        "#064E3B", "#10B981", "#6EE7B7", "#059669",
    )
    ax, amw, ascale = gx1 + 188, 300, 68.0
    for t in (0, 15, 30, 45, 60):
        tx = ax + (t / ascale) * amw
        parts.append(
            f'<line x1="{tx:.1f}" y1="{gy1 + 66}" x2="{tx:.1f}" y2="{gy1 + 226}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{tx:.1f}" y="{gy1 + 242}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.2">{t}</text>\n'
        )
    draw_bar_row(ax, amw, ascale, gy1 + 82, "tandem v0.7.3 + MTP", g_tand, C_TAND, f"{g_tand:.2f} tok/s ★", is_win=True, bar_h=28)
    draw_bar_row(ax, amw, ascale, gy1 + 128, "Track 3D W1 + MTP", g_t3d, C_T3D, f"{g_t3d:.2f} tok/s", bar_h=26)
    draw_bar_row(ax, amw, ascale, gy1 + 174, "PolyStrata (FP16 KV*)", g_poly, C_POLY, f"{g_poly:.2f} (-63.3%)", bar_h=26)
    parts.append(
        f'<rect x="{gx1 + 18}" y="{gy1 + 254}" width="{col_w - 36}" height="34" rx="7" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="0.9"/>\n'
        f'<text x="{gx1 + 30}" y="{gy1 + 275}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="10.6">'
        f'<tspan fill="#34D399" font-family="{FONT_MONO}" font-weight="700">tandem live: {g_tand_live:.2f}</tspan>'
        f' · 8K: {g_tand_pp:.1f} pp / {g_tand_8k:.1f} tg · *PolyStrata lacks q8_0 KV on gemma4 ({g_poly_pp:.1f} pp / {g_poly_8k:.1f} tg)</text>\n'
    )

    # ==================== PANEL B: Qwen4-35B-A3B Novel Decode (Top-Right) ====================
    draw_card(
        gx2, gy1, col_w, row_h,
        "B. Qwen4-35B-A3B Novel Decode (IQ3_XXS)",
        "Same GSQ-RCO weights · RAM-prewarmed PLE vs cold spinning HDD",
        "CROWN: PolyStrata",
        "#2E1065", "#8B5CF6", "#DDD6FE", "#7C3AED",
    )
    bx, bmw, bscale = gx2 + 188, 286, 56.0
    for t in (0, 15, 30, 45):
        tx = bx + (t / bscale) * bmw
        parts.append(
            f'<line x1="{tx:.1f}" y1="{gy1 + 66}" x2="{tx:.1f}" y2="{gy1 + 228}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{tx:.1f}" y="{gy1 + 242}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.2">{t}</text>\n'
        )
    draw_bar_row(bx, bmw, bscale, gy1 + 76, "PolyStrata (PLE RAM)", q_poly_novel, C_POLY, f"{q_poly_novel:.2f} ★ (pk {q_poly_hi:.0f})", is_win=True, bar_h=24)
    draw_bar_row(bx, bmw, bscale, gy1 + 109, "tandem v0.7.3 + DF", q_tand_df["novel_tg"], C_TAND, f"{q_tand_df['novel_tg']:.2f} tok/s", bar_h=22)
    draw_bar_row(bx, bmw, bscale, gy1 + 140, "tandem v0.7.3 + MTP", q_tand_mtp["novel_tg"], C_TAND, f"{q_tand_mtp['novel_tg']:.2f} tok/s", bar_h=22)
    draw_bar_row(bx, bmw, bscale, gy1 + 171, "Track 3D W1 + MTP", q_t3d_novel, C_T3D, f"{q_t3d_novel:.2f} tok/s", bar_h=22)
    draw_bar_row(bx, bmw, bscale, gy1 + 202, "PolyStrata (cold HDD!)", q_poly_cold_tg, C_WARN, f"{q_poly_cold_tg:.2f} (-74% trap!)", hatched=True, bar_h=20)
    parts.append(
        f'<rect x="{gx2 + 18}" y="{gy1 + 254}" width="{col_w - 36}" height="34" rx="7" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="0.9"/>\n'
        f'<text x="{gx2 + 30}" y="{gy1 + 275}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="10.5">'
        f'<tspan fill="#A78BFA" font-family="{FONT_MONO}" font-weight="700">+50.3% vs MTP</tspan>'
        f' · 10/10 code ({q_poly_code:.1f}) · {q_poly_vram} MiB · UD-Q4_K_M: tandem {q_tand_q4_df:.2f} vs Poly {q_poly_q4:.2f}</text>\n'
    )

    # ==================== PANEL C: Qwen4-35B-A3B @ 8K Context (Bottom-Left) ====================
    draw_card(
        gx1, gy2, col_w, row_h,
        "C. Qwen4-35B-A3B @ 8K Context (IQ3_XXS)",
        "100% 8K needle PASS on all 3 engines · Cold prefill (pp) & decode (tg)",
        "CROWN: tandem.cpp",
        "#064E3B", "#10B981", "#6EE7B7", "#059669",
    )
    cx, cmw = gx1 + 178, 326

    # Sub-header C1: Prefill
    parts.append(
        f'<text x="{gx1 + 20}" y="{gy2 + 78}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">8K PREFILL (pp, tok/s)</text>\n'
    )
    scale_pp = 640.0
    m4_x = cx + (m4_4k_pp / scale_pp) * cmw
    parts.append(
        f'<line x1="{m4_x:.1f}" y1="{gy2 + 86}" x2="{m4_x:.1f}" y2="{gy2 + 162}" stroke="{C_WARN}" stroke-width="1.4" stroke-dasharray="4,3"/>\n'
        f'<text x="{m4_x:.1f}" y="{gy2 + 78}" text-anchor="middle" fill="#FBBF24" font-family="{FONT_MONO}" font-size="9.3" font-weight="600">M4 4K: {m4_4k_pp:.0f}</text>\n'
    )
    draw_bar_row(cx, cmw, scale_pp, gy2 + 88, "tandem DF / MTP", q_tand_df["lc_8k_pp"], C_TAND, f"{q_tand_df['lc_8k_pp']:.1f} ★ (MTP {q_tand_mtp['lc_8k_pp']:.0f})", is_win=True, bar_h=19)
    draw_bar_row(cx, cmw, scale_pp, gy2 + 114, "Track 3D W1 MTP", q_t3d_pp, C_T3D, f"{q_t3d_pp:.1f} pp", bar_h=18)
    draw_bar_row(cx, cmw, scale_pp, gy2 + 139, "PolyStrata", q_poly_pp, C_POLY, f"{q_poly_pp:.1f} pp", bar_h=18)

    # Divider
    parts.append(f'<line x1="{gx1 + 20}" y1="{gy2 + 167}" x2="{gx1 + col_w - 20}" y2="{gy2 + 167}" stroke="{theme["border"]}" stroke-width="0.9"/>\n')

    # Sub-header C2: 8K Cold Decode
    parts.append(
        f'<text x="{gx1 + 20}" y="{gy2 + 185}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">8K COLD DECODE (tg, tok/s)</text>\n'
    )
    scale_tg = 48.0
    draw_bar_row(cx, cmw, scale_tg, gy2 + 193, "tandem MTP", q_tand_mtp["lc_8k_tg"], C_TAND, f"{q_tand_mtp['lc_8k_tg']:.1f} tg ★", is_win=True, bar_h=19)
    draw_bar_row(cx, cmw, scale_tg, gy2 + 219, "PolyStrata", q_poly_8k_f1, C_POLY, f"{q_poly_8k_f0:.1f}–{q_poly_8k_f1:.1f} tg", bar_h=18)
    draw_bar_row(cx, cmw, scale_tg, gy2 + 244, "Track 3D W1 MTP", q_t3d_8k, C_T3D, f"{q_t3d_8k:.1f} tg", bar_h=18)

    parts.append(
        f'<text x="{gx1 + 20}" y="{gy2 + 286}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.3">'
        f'tandem.cpp holds ~2.0× faster 8K prefill + mmproj vision · PolyStrata wins short novel decode (+50.3%)</text>\n'
    )

    # ==================== PANEL D: Inkling-2-Mini (Bottom-Right) ====================
    draw_card(
        gx2, gy2, col_w, row_h,
        "D. Inkling-2-Mini (IQ2_S, Looped MoE)",
        "Novel mean decode (tok/s) · Even at 98.6% PolyStrata cache hit",
        "CROWN: Track 3D",
        "#0C4A6E", "#0EA5E9", "#BAE6FD", "#0284C7",
    )
    dx, dmw, dscale = gx2 + 188, 300, 36.0
    for t in (0, 10, 20, 30):
        tx = dx + (t / dscale) * dmw
        parts.append(
            f'<line x1="{tx:.1f}" y1="{gy2 + 66}" x2="{tx:.1f}" y2="{gy2 + 226}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{tx:.1f}" y="{gy2 + 242}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="10.2">{t}</text>\n'
        )
    draw_bar_row(dx, dmw, dscale, gy2 + 78, "Track 3D + DSpark", i_t3d, C_T3D, f"{i_t3d:.2f} tok/s ★", is_win=True, bar_h=26)
    draw_bar_row(dx, dmw, dscale, gy2 + 118, "PolyStrata (solo)", i_poly_solo, C_POLY, f"{i_poly_solo:.2f} (-66.0%)", bar_h=24)
    draw_bar_row(dx, dmw, dscale, gy2 + 156, "PolyStrata + DSpark", i_poly_ds, C_POLY, f"{i_poly_ds:.2f} (-74.4%)", bar_h=24)
    # tandem.cpp broken pill row
    parts.append(
        f'<text x="{dx - 10}" y="{gy2 + 210}" text-anchor="end" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="11.3">tandem v0.7.3</text>\n'
        f'<rect x="{dx}" y="{gy2 + 194}" width="268" height="24" rx="5" fill="#450A0A" stroke="{C_BAD}" stroke-width="1"/>\n'
        f'<text x="{dx + 134}" y="{gy2 + 210}" text-anchor="middle" fill="#FCA5A5" font-family="{FONT_MONO}" font-size="10.3" font-weight="700">'
        f'BROKEN (IMA crash / 0/10 code)</text>\n'
    )
    parts.append(
        f'<rect x="{gx2 + 18}" y="{gy2 + 254}" width="{col_w - 36}" height="34" rx="7" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="0.9"/>\n'
        f'<text x="{gx2 + 30}" y="{gy2 + 275}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="10.5">'
        f'<tspan fill="#38BDF8" font-family="{FONT_MONO}" font-weight="700">Track 3D 8K: {i_t3d_8k:.2f} tg</tspan>'
        f' · PolyStrata WIDE_MMA needs sm_80+ (no Tensor Cores on GTX 1070)</text>\n'
    )

    # ==================== FOOTER: 4-Engine Production Routing ====================
    fy = 760
    fh = 112
    parts.append(
        f'<rect x="34" y="{fy}" width="{W - 68}" height="{fh}" rx="11" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="1.1"/>\n'
        f'<text x="54" y="{fy + 25}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="12.2" font-weight="700">'
        f'4-Engine Production llama-swap.yaml Routing (0 MiB idle VRAM when unloaded):</text>\n'
    )

    chips = [
        (54, fy + 36, 286, C_POLY, "PolyStrata strata-poly v0.1.66", f"qwen4-fast · {q_poly_novel:.1f} tok/s (PLE RAM)"),
        (352, fy + 36, 304, C_TAND, "tandem.cpp v0.7.3", f"gemma4 {g_tand:.1f} · qwen4 8K {q_tand_mtp['lc_8k_pp']:.0f} pp / {q_tand_mtp['lc_8k_tg']:.1f} tg"),
        (668, fy + 36, 328, C_T3D, "Track 3D /opt/llama-cpp", f"inkling {i_t3d:.1f} · nemo-95B 16.4 · muse 10.2"),
        (1008, fy + 36, 238, "#FBBF24", "/opt/llama-cpp-loyal6gb", "loyal-6gb (26.9B) · 6.7 tok/s"),
    ]
    for chx, chy, chw, chcol, chname, chdesc in chips:
        parts.append(
            f'<rect x="{chx}" y="{chy}" width="{chw}" height="44" rx="7" fill="#0D1117" stroke="{chcol}" stroke-width="1"/>\n'
            f'<text x="{chx + 12}" y="{chy + 17}" fill="{chcol}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">{esc(chname)}</text>\n'
            f'<text x="{chx + 12}" y="{chy + 34}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="9.8">{esc(chdesc)}</text>\n'
        )

    parts.append(
        f'<text x="54" y="{fy + 99}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.7">'
        f'Forensic note: gemm_f32_parity passed 5,201 / 5,201 bitwise equal (up to 1.59× vs FP16 cuBLAS) — '
        f'symbol inspection + A/B runs ({q_poly_novel:.2f} vs {q_poly_f321["novel_tg"]:.2f}) confirm STRATA_DENSE_F32=1 is wired in strata, not strata-poly.</text>\n'
    )

    parts.append("</svg>\n")
    return "".join(parts), W, H


def main() -> int:
    w3 = json.loads((ROOT / "results/polystrata_wave3_gtx1070.json").read_text())
    w2 = json.loads((ROOT / "results/tandem_v073_wave2_gtx1070.json").read_text())
    m4 = json.loads((ROOT / "results/m4_splash_moeshift_bench.json").read_text())

    svg_str, w, h = build_chart8(w3, w2, m4, THEMES["dark"])
    out_dir = ROOT / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "chart8_four_engine_showdown.svg"
    png_path = out_dir / "chart8_four_engine_showdown.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    print(f"SVG {svg_path} ({w}x{h})")
    backend = render_pngs([(svg_path, png_path, w, h)], scale=2.0)
    print(f"PNG {png_path} ({w * 2}x{h * 2}) [{backend}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
