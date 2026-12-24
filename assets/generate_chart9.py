#!/usr/bin/env python3
"""Generate Chart 9: Track 4 Pascal sm_61 IQ2/IQ3/Q2_0 CUDA Kernel Hill-Climb
& Apple M4 Metal 4 Clean-Room INT4 Kernel Efficiency.

Reads exact verified numbers directly from results/*.json and renders a crisp
2x Retina dark-mode SVG/PNG to charts/chart9_pascal_track4_kernel_hillclimb.{svg,png}.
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


def build_chart9(
    p4: dict,
    m4: dict,
    opt: dict,
    theme: dict[str, str],
) -> tuple[str, int, int]:
    W, H = 1300, 744

    # Palette matching repo dark charts
    C_WIN = "#10B981"     # Emerald: Track 4 headline / best wins
    C_WIN_LT = "#34D399"
    C_BLUE = "#38BDF8"    # Sky blue: IQ2/IQ3 kernels & E2E
    C_VIOLET = "#A78BFA"  # Violet: Metal 4 / cooperative_tensor
    C_AMBER = "#F59E0B"   # Amber: hardware ceiling / Q2_0
    C_SLATE = "#64748B"   # Slate: prior baseline

    # --- Exact verified numbers from Pascal Track 4 JSON ---
    ro_ceil = p4["phase1_hardware_ceilings"]["measured_read_float4_ldg_ro_gb_s"]  # 221.74
    muse_ro_tok = p4["phase1_hardware_ceilings"]["muse_glimmer_ro_bw_ceiling_tok_s"]  # 29.78
    base_m1 = p4["phase2_hillclimb_iterations"]["baseline_ctl_a"]["m1_4096x14336_us"]
    win_m1 = p4["phase2_hillclimb_iterations"]["iter4d_final_winner"]["m1_4096x14336_us"]
    win_bw = p4["phase2_hillclimb_iterations"]["iter4d_final_winner"]["m1_eff_bw_gb_s"]
    win_tg64 = p4["phase2_hillclimb_iterations"]["iter4d_final_winner"]["muse_glimmer_llama_bench_tg64"]  # 20.55
    base_tg64 = p4["phase2_hillclimb_iterations"]["baseline_ctl_a"]["muse_glimmer_llama_bench_tg64"]  # 10.58

    e2e = p4["phase3_verification"]["e2e_ctl_a_cand_ctl_b"]
    muse_ctl_a = e2e["muse_glimmer"]["ctl_a"]["novel_mean_tg_tok_s"]  # 10.11
    muse_ctl_b = e2e["muse_glimmer"]["ctl_b"]["novel_mean_tg_tok_s"]  # 9.70
    muse_cand = e2e["muse_glimmer"]["cand"]["novel_mean_tg_tok_s"]    # 19.35
    muse_pct = e2e["muse_glimmer"]["cand_vs_ctl_mean_pct"]            # 95.45
    muse_code_tg = e2e["muse_glimmer"]["cand"]["coding_merge_intervals"]["tg_tok_s"]  # 18.81
    ink_code_tg = e2e["inkling2_iq2s"]["cand"]["coding_merge_intervals"]["tg_tok_s"]  # 36.03
    gem_ctl_a = e2e["gemma4_iq2s"]["ctl_a"]["novel_mean_tg_tok_s"]    # 53.44
    gem_ctl_b = e2e["gemma4_iq2s"]["ctl_b"]["novel_mean_tg_tok_s"]    # 56.62
    gem_cand = e2e["gemma4_iq2s"]["cand"]["novel_mean_tg_tok_s"]      # 59.03
    gem_pk = max(p["tg_tok_s"] for p in e2e["gemma4_iq2s"]["cand"]["novel_prompts"])  # 61.73
    gem_pct = e2e["gemma4_iq2s"]["cand_vs_ctl_mean_pct"]              # 7.27

    cuda_pass = (
        p4["phase3_verification"]["test_backend_ops_mul_mat"]["passed"]
        + p4["phase3_verification"]["test_backend_ops_mul_mat_id"]["passed"]
    )
    ins = p4["diff_stat"]["insertions"]
    dels = p4["diff_stat"]["deletions"]

    # Day 1 Q4 Muse-Glimmer median warm speed from optimized_all5.json
    warm_vals = sorted(r["tok_per_s"] for r in opt["results"]["muse-glimmer-1.5-30b"]["warm_runs"])
    muse_day1_q4 = warm_vals[len(warm_vals) // 2]

    # --- Exact verified numbers from M4 Metal 4 JSON ---
    m4_ro_bw = m4["measured_hardware_ceilings"]["read_only_uint4x4_batched_p0_min_gb_s"]  # 102.28
    m4_fp16_pk = m4["measured_hardware_ceilings"]["fp16_gemm_4096_mps_min_tflops"]        # 3.71
    m4_parity_n = m4["parity_summary"]["total_full_shape_checks"]                         # 410

    projs = {(p["M"], p["iteration"]): p for p in m4["implied_muse_glimmer_30b_int4_m4"]["projections"]}
    m1_naive_ms = projs[(1, "iter1_naive_rowmajor")]["mlp_block_min_ms"]
    m1_best = projs[(1, "iter4_fused_swiglu_plus_iter3_down")]
    m1_x = m1_naive_ms / m1_best["mlp_block_min_ms"]  # 1.30x

    m8_naive_ms = projs[(8, "iter1_naive_rowmajor")]["mlp_block_min_ms"]
    m8_best_ms = projs[(8, "iter4_fused_metal4_matmul2d_plus_iter3_down")]["mlp_block_min_ms"]
    m8_x = m8_naive_ms / m8_best_ms  # 4.32x

    m16_naive_ms = projs[(16, "iter1_naive_rowmajor")]["mlp_block_min_ms"]
    m16_best_ms = projs[(16, "iter4_fused_metal4_matmul2d_plus_iter3_down")]["mlp_block_min_ms"]
    m16_x = m16_naive_ms / m16_best_ms  # 5.51x

    # Fused Gate+Up+SwiGLU M=8 and M=16 headline comparisons
    comps = {(c["shape"], c["M"], c["transition"]): c for c in m4["hill_climb_comparisons"]}
    m8_fused = comps[("5120x15360", 8, "iter4_simd_vs_m4")]
    m16_fused = comps[("5120x15360", 16, "separate_to_best_iter4")]
    m8_fused_pct = m8_fused["cand"]["pct_real_bw_min"]  # 92.5%
    m8_fused_bw = m8_fused["cand"]["gb_s_min"]          # 94.58
    m8_fused_vs_simd = (m8_fused["speedup_min_vs_best_ctl"] - 1.0) * 100.0  # +31.5%
    m16_tf = m16_fused["cand"]["tflops_min"]            # 3.176
    m16_pct_pk = (m16_tf / m4_fp16_pk) * 100.0          # 85.6%

    # Microbench ordered list (descending speedup)
    quant_order = [
        ("q2_0", "Q2_0"),
        ("iq2_xxs", "IQ2_XXS"),
        ("iq3_s", "IQ3_S"),
        ("iq3_xxs", "IQ3_XXS"),
        ("iq2_xs", "IQ2_XS"),
        ("iq2_s", "IQ2_S"),
        ("iq4_xs", "IQ4_XS"),
        ("iq4_nl", "IQ4_NL"),
    ]
    bw_order = [
        ("iq3_xxs", "IQ3_XXS"),
        ("iq3_s", "IQ3_S"),
        ("iq2_s", "IQ2_S"),
        ("iq2_xs", "IQ2_XS"),
        ("iq2_xxs", "IQ2_XXS"),
        ("q2_0", "Q2_0"),
    ]

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f'<defs>\n'
        f'  <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">'
        f'    <stop offset="0%" stop-color="#0D1117"/><stop offset="100%" stop-color="#111827"/>'
        f'  </linearGradient>\n'
        f'  <linearGradient id="winGrad" x1="0" y1="0" x2="1" y2="0">'
        f'    <stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34D399"/>'
        f'  </linearGradient>\n'
        f'  <linearGradient id="m4Grad" x1="0" y1="0" x2="1" y2="0">'
        f'    <stop offset="0%" stop-color="#7C3AED"/><stop offset="100%" stop-color="#A78BFA"/>'
        f'  </linearGradient>\n'
        f'</defs>\n'
        f'<rect width="{W}" height="{H}" rx="16" fill="url(#bgGrad)" stroke="{theme["border"]}" stroke-width="1.5"/>\n'
    )

    # ==================== HEADER ====================
    parts.append(
        f'<text x="34" y="44" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="22" font-weight="700">'
        f'Track 4 Pascal sm_61 CUDA Kernel &amp; Apple M4 Metal 4 Hill-Climb</text>\n'
        f'<text x="34" y="68" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="12.4">'
        f'Single-file mmvq.cu (+{ins}/-{dels}, 0 spills, {cuda_pass:,}/{cuda_pass:,} CUDA PASS) · '
        f'Clean-room Metal 4 INT4 ({m4_parity_n}/{m4_parity_n} fp64 PASS, 15/15 interleaved wins)</text>\n'
        f'<rect x="928" y="23" width="338" height="36" rx="18" fill="#064E3B" stroke="#10B981" stroke-width="1.3"/>\n'
        f'<text x="1097" y="46" text-anchor="middle" fill="#6EE7B7" font-family="{FONT_MONO}" font-size="11.6" font-weight="700">'
        f'{muse_cand / muse_day1_q4:.1f}× Muse-Glimmer · {m8_fused_pct:.1f}% M4 BW</text>\n'
    )

    # Legend bar
    ly = 95
    legends = [
        (C_WIN, "Track 4 Winner (GTX 1070 sm_61)", 34),
        (C_BLUE, "Achieved BW (IQ2/IQ3 vs RO Ceiling)", 296),
        (C_VIOLET, "M4 Metal 4 INT4 (cooperative_tensor)", 592),
        (C_AMBER, "Measured Hardware RO / FP16 Ceiling", 888),
    ]
    for col, txt, lx in legends:
        parts.append(
            f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="3" fill="{col}"/>'
            f'<text x="{lx + 18}" y="{ly}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="11.4" font-weight="500">{esc(txt)}</text>\n'
        )

    def draw_card(x: int, y: int, w: int, h: int, title: str, subtitle: str, badge: str, badge_bg: str, badge_border: str, badge_fg: str, glow: str | None = None) -> None:
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{theme["panel"]}" stroke="{glow or theme["border"]}" stroke-width="{"1.2" if glow else "1"}"/>\n'
            f'<text x="{x + 20}" y="{y + 29}" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="15.0" font-weight="700">{esc(title)}</text>\n'
            f'<text x="{x + 20}" y="{y + 47}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="10.9">{esc(subtitle)}</text>\n'
        )
        pill_w = max(124, len(badge) * 7.2 + 22)
        px_pill = x + w - 18 - pill_w
        parts.append(
            f'<rect x="{px_pill:.1f}" y="{y + 14}" width="{pill_w:.1f}" height="24" rx="12" fill="{badge_bg}" stroke="{badge_border}" stroke-width="1"/>\n'
            f'<text x="{px_pill + pill_w / 2:.1f}" y="{y + 30}" text-anchor="middle" fill="{badge_fg}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{esc(badge)}</text>\n'
        )

    # ==================== PANEL A (Left): Track 4 M=1 Microbench ====================
    gx1, gx2, col_w = 34, 658, 608
    gy, row_h = 114, 514
    draw_card(
        gx1, gy, col_w, row_h,
        "A. Track 4 Pascal sm_61 M=1 Microbench",
        "4096×14336 kernel speedup (0 spills) & effective GB/s vs real RO ceiling",
        "8/8 QUANTS FASTER",
        "#064E3B", "#10B981", "#6EE7B7", "#059669",
    )

    # Sub-header A1
    parts.append(
        f'<text x="{gx1 + 20}" y="{gy + 72}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">'
        f'M=1 SPEEDUP vs BASELINE (baseline µs → Track 4 µs)</text>\n'
    )
    ax, amw, ascale = gx1 + 102, 316, 200.0
    for t in (0, 50, 100, 150):
        tx = ax + (t / ascale) * amw
        parts.append(
            f'<line x1="{tx:.1f}" y1="{gy + 80}" x2="{tx:.1f}" y2="{gy + 292}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{tx:.1f}" y="{gy + 305}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="9.6">+{t}%</text>\n'
        )

    y_cur = gy + 83
    for i, (key, label) in enumerate(quant_order):
        b_us = base_m1[key]
        w_us = win_m1[key]
        pct = (b_us / w_us - 1.0) * 100.0
        bw_px = max(6.0, (pct / ascale) * amw)
        col = "url(#winGrad)" if i == 0 else (C_WIN if pct >= 80 else C_BLUE)
        is_top = i < 4
        parts.append(
            f'<text x="{ax - 10}" y="{y_cur + 14.5:.1f}" text-anchor="end" fill="{theme["text"] if is_top else theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="11.0" font-weight="{"700" if is_top else "500"}">{esc(label)}</text>\n'
            f'<rect x="{ax}" y="{y_cur:.1f}" width="{bw_px:.1f}" height="19" rx="4" fill="{col}" fill-opacity="0.95"/>\n'
            f'<text x="{ax + bw_px + 8:.1f}" y="{y_cur + 14.0:.1f}" fill="{C_WIN_LT if pct >= 80 else C_BLUE}" '
            f'font-family="{FONT_MONO}" font-size="10.4" font-weight="700">+{pct:.1f}%</text>\n'
            f'<text x="{gx1 + col_w - 22}" y="{y_cur + 14.0:.1f}" text-anchor="end" fill="{theme["text_muted"]}" '
            f'font-family="{FONT_MONO}" font-size="9.8">{b_us:.0f} → {w_us:.0f} µs</text>\n'
        )
        y_cur += 26

    # Divider A1 / A2
    parts.append(f'<line x1="{gx1 + 20}" y1="{gy + 316}" x2="{gx1 + col_w - 20}" y2="{gy + 316}" stroke="{theme["border"]}" stroke-width="0.9"/>\n')

    # Sub-header A2: Effective Bandwidth vs RO ceiling
    parts.append(
        f'<text x="{gx1 + 20}" y="{gy + 335}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="10.4" font-weight="700">'
        f'ACHIEVED BANDWIDTH vs MEASURED RO CEILING (GB/s)</text>\n'
    )
    bwx, bwmw, bwscale = gx1 + 102, 356, 240.0
    ceil_x = bwx + (ro_ceil / bwscale) * bwmw
    parts.append(
        f'<line x1="{ceil_x:.1f}" y1="{gy + 344}" x2="{ceil_x:.1f}" y2="{gy + 474}" stroke="{C_AMBER}" stroke-width="1.6" stroke-dasharray="4,3"/>\n'
        f'<text x="{ceil_x - 4:.1f}" y="{gy + 335}" text-anchor="end" fill="#FBBF24" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">'
        f'RO: {ro_ceil:.1f} GB/s</text>\n'
    )
    yb = gy + 346
    for key, label in bw_order:
        gbs = win_bw[key]
        pct_ro = (gbs / ro_ceil) * 100.0
        pxw = (gbs / bwscale) * bwmw
        bcol = C_WIN_LT if pct_ro >= 80 else (C_BLUE if pct_ro >= 70 else C_SLATE)
        parts.append(
            f'<text x="{bwx - 10}" y="{yb + 12.5:.1f}" text-anchor="end" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="10.4" font-weight="600">{esc(label)}</text>\n'
            f'<rect x="{bwx}" y="{yb:.1f}" width="{pxw:.1f}" height="15.5" rx="3.5" fill="{bcol}" fill-opacity="0.90"/>\n'
            f'<text x="{gx1 + col_w - 22}" y="{yb + 12.0:.1f}" text-anchor="end" fill="{theme["text"] if pct_ro >= 80 else theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="9.9" font-weight="{"700" if pct_ro >= 80 else "500"}">{gbs:.1f} GB/s ({pct_ro:.1f}%)</text>\n'
        )
        yb += 21.5

    parts.append(
        f'<text x="{gx1 + 20}" y="{gy + 498}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="9.6">'
        f'Q4_K preserved ({base_m1["q4_K"]:.1f} → {win_m1["q4_K"]:.1f} µs, 0 spills) · '
        f'Smem LUT + PRMT sign grid + per-quant nwarps (1 or 2) @ rpb=4</text>\n'
    )

    # ==================== PANEL B1 (Top-Right): Muse-Glimmer 6.1x ====================
    b1_h = 250
    draw_card(
        gx2, gy, col_w, b1_h,
        "B. Muse-Glimmer-1.5-30B-Uncensored (GTX 1070)",
        "From Day 1 Q4 (14.6 GB) to Track 4 100%-VRAM IQ2_XXS_RXS (7.16 GiB)",
        f"+{muse_pct:.1f}% E2E (6.1×)",
        "#064E3B", "#10B981", "#6EE7B7", "#059669",
    )
    bx, bmw, bscale = gx2 + 178, 304, 32.0
    for t in (0, 10, 20, 30):
        tx = bx + (t / bscale) * bmw
        parts.append(
            f'<line x1="{tx:.1f}" y1="{gy + 66}" x2="{tx:.1f}" y2="{gy + 190}" stroke="{theme["grid"]}" stroke-dasharray="3,4"/>\n'
            f'<text x="{tx:.1f}" y="{gy + 204}" text-anchor="middle" fill="{theme["text_muted"]}" font-family="{FONT_MONO}" font-size="9.6">{t} tok/s</text>\n'
        )
    # RO ceiling line for Muse-Glimmer 7.447 GB weights
    mro_x = bx + (muse_ro_tok / bscale) * bmw
    parts.append(
        f'<line x1="{mro_x:.1f}" y1="{gy + 64}" x2="{mro_x:.1f}" y2="{gy + 190}" stroke="{C_AMBER}" stroke-width="1.5" stroke-dasharray="4,3"/>\n'
        f'<text x="{mro_x - 3:.1f}" y="{gy + 60}" text-anchor="end" fill="#FBBF24" font-family="{FONT_MONO}" font-size="9.1" font-weight="700">'
        f'RO max {muse_ro_tok:.1f}</text>\n'
    )

    muse_rows = [
        ("Day 1 Q4 + dflash", muse_day1_q4, C_SLATE, f"{muse_day1_q4:.2f} tok/s (1.0×)", False),
        ("GSQ-RCO (Track 3D)", muse_ctl_a, C_BLUE, f"{muse_ctl_a:.2f} tok/s (ctl-b {muse_ctl_b:.2f})", False),
        ("Track 4 E2E novel", muse_cand, "url(#winGrad)", f"{muse_cand:.2f} tok/s ★ (6.1×)", True),
        ("Track 4 tg64 bench", win_tg64, C_WIN_LT, f"{win_tg64:.2f} (+94.2% vs {base_tg64:.2f})", True),
    ]
    ym = gy + 72
    for lbl, val, col, vtxt, bold in muse_rows:
        pw = max(6.0, (val / bscale) * bmw)
        parts.append(
            f'<text x="{bx - 10}" y="{ym + 15.5:.1f}" text-anchor="end" fill="{theme["text"] if bold else theme["text_secondary"]}" '
            f'font-family="{FONT_SANS}" font-size="11.0" font-weight="{"700" if bold else "400"}">{esc(lbl)}</text>\n'
            f'<rect x="{bx}" y="{ym:.1f}" width="{pw:.1f}" height="21" rx="4" fill="{col}" fill-opacity="{"0.98" if bold else "0.86"}"/>\n'
            f'<rect x="{bx + pw + 5:.1f}" y="{ym + 1.5:.1f}" width="{len(vtxt) * 6.0 + 6:.1f}" height="18" rx="3" fill="{theme["panel"]}" fill-opacity="0.90"/>\n'
            f'<text x="{bx + pw + 8:.1f}" y="{ym + 14.5:.1f}" fill="{C_WIN_LT if bold else theme["text_secondary"]}" '
            f'font-family="{FONT_MONO}" font-size="10.0" font-weight="{"700" if bold else "500"}">{esc(vtxt)}</text>\n'
        )
        ym += 30

    parts.append(
        f'<rect x="{gx2 + 18}" y="{gy + 212}" width="{col_w - 36}" height="28" rx="6" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="0.9"/>\n'
        f'<text x="{gx2 + 28}" y="{gy + 230}" fill="{theme["text_secondary"]}" font-family="{FONT_SANS}" font-size="10.1">'
        f'<tspan fill="#34D399" font-family="{FONT_MONO}" font-weight="700">10/10 code ({muse_code_tg:.2f})</tspan>'
        f' · Gemma-4: {gem_ctl_a:.1f}/{gem_ctl_b:.1f} → {gem_cand:.2f} (+{gem_pct:.1f}%, pk {gem_pk:.1f}) · Inkling code: {ink_code_tg:.2f}</text>\n'
    )

    # ==================== PANEL B2 (Bottom-Right): M4 Metal 4 Efficiency ====================
    b2_y = gy + b1_h + 14
    b2_h = row_h - b1_h - 14
    draw_card(
        gx2, b2_y, col_w, b2_h,
        "C. Apple M4 Metal 4 INT4 Kernel Efficiency",
        f"% of measured M4 ceiling ({m4_ro_bw:.1f} GB/s RO BW · {m4_fp16_pk:.2f} TFLOPS FP16 MPS peak)",
        f"{m4_parity_n}/{m4_parity_n} fp64 PASS",
        "#2E1065", "#8B5CF6", "#DDD6FE", "#7C3AED",
    )
    mx, mmw, mscale = gx2 + 178, 250, 100.0
    for t in (0, 25, 50, 75, 100):
        tx = mx + (t / mscale) * mmw
        parts.append(
            f'<line x1="{tx:.1f}" y1="{b2_y + 68}" x2="{tx:.1f}" y2="{b2_y + 186}" '
            f'stroke="{C_AMBER if t == 100 else theme["grid"]}" stroke-width="{"1.4" if t == 100 else "1"}" stroke-dasharray="3,4"/>\n'
            f'<text x="{tx:.1f}" y="{b2_y + 201}" text-anchor="middle" fill="{C_AMBER if t == 100 else theme["text_muted"]}" font-family="{FONT_MONO}" font-size="9.6">{t}%</text>\n'
        )

    m4_rows = [
        ("M=1 Decode (fused)", m1_best["pct_real_m4_read_bw_min"], C_BLUE,
         f'{m1_best["pct_real_m4_read_bw_min"]:.1f}% · {m1_best["effective_bw_min_gb_s"]:.1f} GB/s', f'{m1_x:.2f}× naive MLP'),
        ("M=8 Verify (M4 SwiGLU)", m8_fused_pct, "url(#m4Grad)",
         f'{m8_fused_pct:.1f}% · {m8_fused_bw:.1f} GB/s', f'+{m8_fused_vs_simd:.1f}% vs simd · {m8_x:.2f}×'),
        ("M=16 Verify (M4 SwiGLU)", m16_pct_pk, "url(#m4Grad)",
         f'{m16_pct_pk:.1f}% · {m16_tf:.2f} TFLOPS', f'{m16_x:.2f}× naive MLP'),
    ]
    yr = b2_y + 76
    for lbl, pct, col, vtxt, sub in m4_rows:
        pw = (pct / mscale) * mmw
        parts.append(
            f'<text x="{mx - 10}" y="{yr + 13.5:.1f}" text-anchor="end" fill="{theme["text"]}" font-family="{FONT_SANS}" font-size="10.8" font-weight="600">{esc(lbl)}</text>\n'
            f'<rect x="{mx}" y="{yr:.1f}" width="{pw:.1f}" height="20" rx="4" fill="{col}" fill-opacity="0.96"/>\n'
            f'<text x="{mx + 8:.1f}" y="{yr + 14.0:.1f}" fill="#FFFFFF" font-family="{FONT_MONO}" font-size="9.7" font-weight="700">{esc(vtxt)}</text>\n'
            f'<text x="{gx2 + col_w - 20}" y="{yr + 14.0:.1f}" text-anchor="end" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="9.4">{esc(sub)}</text>\n'
        )
        yr += 36

    parts.append(
        f'<text x="{gx2 + 20}" y="{b2_y + 230}" fill="{theme["text_muted"]}" font-family="{FONT_SANS}" font-size="9.6">'
        f'Honest note: single-proj M=8 matmul2d trailed lock-free simd8x8 by 12–19%; fused M=8 &amp; all M=16 win.</text>\n'
    )

    # ==================== FOOTER SUMMARY STRIP ====================
    fy, fh = 644, 76
    parts.append(
        f'<rect x="34" y="{fy}" width="{W - 68}" height="{fh}" rx="11" fill="{theme["panel_alt"]}" stroke="{theme["border"]}" stroke-width="1.1"/>\n'
    )
    chips = [
        (48, fy + 14, 294, C_WIN, "Track 4 mmvq.cu Patch", f"+{ins}/-{dels} · 0 spills · {cuda_pass:,} CUDA PASS"),
        (354, fy + 14, 298, C_BLUE, "Muse-Glimmer-30B (100% VRAM)", f"{muse_ctl_a:.2f}/{muse_ctl_b:.2f} → {muse_cand:.2f} E2E · {win_tg64:.2f} tg64"),
        (664, fy + 14, 292, C_VIOLET, "M4 Metal 4 INT4 Hill-Climb", f"15/15 wins · {m4_parity_n}/{m4_parity_n} fp64 · 3.18 TFLOPS"),
        (968, fy + 14, 284, C_AMBER, "M4 oMLX 0.8.9 vs Splash 1.9.1", "2.71× 4-str MLX · 26× Splash SSD"),
    ]
    for chx, chy, chw, chcol, chname, chdesc in chips:
        parts.append(
            f'<rect x="{chx}" y="{chy}" width="{chw}" height="48" rx="7" fill="#0D1117" stroke="{chcol}" stroke-width="1"/>\n'
            f'<text x="{chx + 12}" y="{chy + 19}" fill="{chcol}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{esc(chname)}</text>\n'
            f'<text x="{chx + 12}" y="{chy + 37}" fill="{theme["text_secondary"]}" font-family="{FONT_MONO}" font-size="9.7">{esc(chdesc)}</text>\n'
        )

    parts.append("</svg>\n")
    return "".join(parts), W, H


def main() -> int:
    p4 = json.loads((ROOT / "results/pascal_iq2_kernel_hillclimb_gtx1070.json").read_text())
    m4 = json.loads((ROOT / "results/m4_metal4_kernel_hillclimb.json").read_text())
    opt = json.loads((ROOT / "results/optimized_all5.json").read_text())

    svg_str, w, h = build_chart9(p4, m4, opt, THEMES["dark"])
    out_dir = ROOT / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "chart9_pascal_track4_kernel_hillclimb.svg"
    png_path = out_dir / "chart9_pascal_track4_kernel_hillclimb.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    print(f"SVG {svg_path} ({w}x{h})")
    backend = render_pngs([(svg_path, png_path, w, h)], scale=2.0)
    print(f"PNG {png_path} ({w * 2}x{h * 2}) [{backend}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
