# GTX 1070 Local AI & NVIDIA NOCA Server — 26B–95B MoE Benchmarks & `llama.cpp` Patches

[![CI](https://github.com/kaswani29/gtx1070-local-ai-noca/actions/workflows/ci.yml/badge.svg)](https://github.com/kaswani29/gtx1070-local-ai-noca/actions/workflows/ci.yml) · **[Benchmark Explorer](https://kaswani29.github.io/gtx1070-local-ai-noca/)** · [Offline HTML](docs/index.html)

![2-Machine Hybrid Local AI Stack: Apple M4 Mac mini and 2016 GTX 1070 8 GB + 48 GB RAM PC](assets/hero_hybrid_stack.png)

Reviving an old **2016 EVGA GTX 1070 (8 GB)** + **48 GB DDR4-2133 RAM** desktop into a **100% native, headless Ubuntu 24.04.5 LTS** inference server running **late-2026 frontier MoE models (26B–95B)** over LAN (**28 tok/s honest novel / 41 tok/s warm repeat**) — driving **coding agents** and **NVIDIA NOCA** desktop/browser automation from an **Apple M4 Mac mini**.

### Open-Source Ecosystem & Upstream `llama.cpp` Contributions

| Repo / Upstream Link | What It Does |
|---|---|
| **[`kaswani29/gtx1070-local-ai-noca`](https://github.com/kaswani29/gtx1070-local-ai-noca)** | This repo — full benchmarks, honest novel-prompt suite, charts, `llama-swap.yaml`, NOCA setup & raw JSONs |
| **[`kaswani29/pascal-turbo`](https://github.com/kaswani29/pascal-turbo)** | Native Pascal (`sm_61`) CUDA 12.8 fork of `tandem.cpp`/`llama.cpp` — `FA Q8_0 KV` (`+66–151%`), hoistable `Q4_K` (`+75.5%`), Gemma-4 `67.1 tok/s` (`+10.5%`), Qwen4 `28.6–33.5 tok/s` ([raw JSON](results/pascal_turbo_v1_gtx1070.json)) |
| **[`kaswani29/pascal-moe-tuner`](https://github.com/kaswani29/pascal-moe-tuner)** | Zero-dep CLI auto-tuner for 8–16 GB GPUs (`--moe-cache-mib`, `cpu-share`, `-ncmoe`, `dflash`/`dspark`/`mtp` → `llama-swap.yaml`) |
| **[`kaswani29/apple-use`](https://github.com/kaswani29/apple-use)** | 1.3 MB Swift 6 Apple Silicon Computer-Use Engine (`macOS 15–27`, AX + Vision ANE **19.3 ms**, 0.88 µs risk gate, MCP + NOCA + CLI) |
| **[`kaswani29/apple-noca-parser`](https://github.com/kaswani29/apple-noca-parser)** | 612 KB native Swift 6 Apple M4 ANE drop-in `noca/parser` + stdio MCP + CLI (*Eyes*: 33–123 ms/frame, 0 GPU VRAM) |
| **[`kaswani29/local-front-door-ai`](https://github.com/kaswani29/local-front-door-ai)** | Free local face recognition & smart door unlock for Wyze, Frigate, Home Assistant & HomeKit ($0 subscription) |
| **[`llama.cpp` PR `#35646`](https://github.com/ggml-org/llama.cpp/pull/35646)** | **Track 1 — Loop-Weighted MoE Cache Priority** (`+6.2%` 8K decode on `Inkling-2-Mini`, `0%` regression on `Qwen4`) |
| **[`cuda-pascal-sm61-fattn-tile-dp4a`](https://github.com/kaswani29/llama.cpp/tree/cuda-pascal-sm61-fattn-tile-dp4a)** | **Track 2 — Pascal `sm_61` Grouped `Q8_0` DP4A FlashAttention** (`+47%` to `+69%`, up to `4.01 TFLOPS`, 4,743/4,743 PASS) |
| **[`llama.cpp` PR `#27721` data](https://github.com/ggml-org/llama.cpp/pull/27721#issuecomment-7979378141)** | GTX 1070 CUDA Graphs regression measurements on dynamic MoE-cached `Qwen4` |

> **Headline result (`build-winner`: custom `llama.cpp 5c9cd37` + native `sm_61` `61-real` + Skylake AVX2 + Track 1 Loop-Weighted MoE Cache + Track 2 Pascal `fattn-tile` DP4A):**
> - **Warm-repeat peak speeds:** **`Qwen4-35B-A3B` hits 40.64 tok/s mean** *(41.82 peak — **3.40× faster than a 24 GB Apple M4 Mac mini's 11.96 tok/s**)*, **`Gemma-4-26B-A4B-it` hits 30.77 tok/s**, **`Inkling-2-Mini` hits 19.72–20.05 tok/s** *(and **21.42 tok/s at 10K** with Track 1 loop priority)*, and **95B `NemoChonk-Nano-95B-A7B` hits 14.91–15.16 tok/s** — all at **33–45 W GPU power**.
> - **100% Honest Never-Repeated Novel-Prompt speeds (3 distinct coding/SQL/asyncio prompts, ZERO repeats!):** Because dynamic MoE caches + `ngram-cache` inflate warm-repeat benchmarks, we also measure strictly novel prompts. On novel prompts, **`Gemma-4-26B-A4B-it` (`-ncmoe 20 -lm none`) is the undisputed all-around king at 28.13 tok/s** *(+ **327.9 tok/s** 8.7K prefill / **23.9 tok/s** 8.7K decode)*, **`Inkling-2-Mini` (`-lm auto` + Track 1) sustains 18.44 tok/s novel & 20.63 tok/s at 10K**, **`NemoChonk-95B` (`-lm auto`) sustains 14.02 tok/s novel**, and **`Qwen4-35B-A3B` (`-lm none` in-graph MoE cache + `dflash,ngram-cache`) jumps 2.1× from 6.46 → 13.54 tok/s novel** *(+ **285.7 tok/s** 8K prefill / **14.50 tok/s** 8K decode)*.

---

## Visual Progression Charts

### Full Visual Showcase (Animated Walkthrough — 2.5s/slide)
![GTX 1070 Visual Progression Showcase](assets/gtx1070_progression.gif)

### Track 4: Pascal `sm_61` `IQ2/IQ3/Q2_0` CUDA Kernel (`+95.5%` Muse-Glimmer, `+176%` `Q2_0`) & M4 Metal 4 Hill-Climb
![Track 4 Pascal sm_61 CUDA Kernel and Apple M4 Metal 4 Hill-Climb](charts/chart9_pascal_track4_kernel_hillclimb.png)

### Wave 3: 3-Engine Pascal Showdown (`PolyStrata` `strata-poly` v0.1.66 `sm_61` — **`46.03 tok/s` on 35B Qwen4!**)
![3 Engines Head-to-Head on a 2016 GTX 1070](charts/chart8_four_engine_showdown.png)

### Wave 2 Records: `ewhacc/tandem.cpp` v0.7.3 on GTX 1070 (Day 1 → **60 tok/s 26B** & **568 pp / 39.6 tg @ 8K 35B**!)
![GTX 1070 Full Progression through Wave 2 tandem.cpp v0.7.3](charts/chart7_tandem_v073_records.png)

### Wave 1 Breakthrough: `ISTA-DASLab` GSQ-RCO Mixed-Precision + MTP / DSpark (Up to **54.86 tok/s** on 2016 GTX 1070!)
![Wave 1 GSQ-RCO Breakthrough on GTX 1070](charts/chart6_gsq_rco_breakthrough.png)

### Dec 2026 Showdown: M4 `Splash 1.9.1 + DFlash2` vs. `MoEShift alpha.12` vs. GTX 1070 (Track 3D, `Loyal-6GB`, `Muse-Glimmer-1.5` 8 GB)
![M4 Splash vs MoEShift vs GTX 1070](charts/chart5_m4_splash_vs_gtx1070.png)

### Honest Novel-Prompt & `-lm none` vs `-lm auto` Benchmarks (`build-winner`)
![Honest Novel-Prompt Benchmarks](assets/chart4_novel_prompt_honest.png)

### Baseline vs. Optimized Across All 5 Models (Warm Repeat vs. Apple M4 Mac mini)
![Baseline vs Optimized Benchmarks](assets/chart1_baseline_vs_optimized.png)

### Step-by-Step Optimization Waterfall (What Change Led to What Gain)
![Optimization Progression Waterfall](assets/chart2_optimization_waterfall.png)

### 8 GB VRAM & Power Efficiency Frontier (26B–95B Models on GTX 1070)
![VRAM Efficiency Frontier](assets/chart3_vram_efficiency.png)

> Want to auto-tune your own 8–16 GB GPU and auto-generate `llama-swap.yaml`? Check out our companion open-source CLI: **[`kaswani29/pascal-moe-tuner`](https://github.com/kaswani29/pascal-moe-tuner)**!

## Hardware & Software Stack

| Component | Ubuntu GPU Server (`ubuntu-gpu.local`) | Operator / Client (`mac-mini`) |
|---|---|---|
| **CPU / GPU** | Intel Core i5-6500 (4c/4t) + **EVGA GTX 1070 (8192 MiB GDDR5, Pascal `sm_61`, no Tensor Cores)** | Apple M4 (10-core GPU) |
| **Memory** | **48 GB DDR4-2133** (`46 GiB` usable — `~780 MiB` idle!) | 24 GB Unified Memory |
| **Storage / Net** | 2 TB Seagate HDD (`ST2000DM006`), Intel Wi-Fi 6 AX200 (`wlp4s0`) | macOS + Docker Desktop `29.8.2` |
| **OS & Driver** | Fresh headless **Ubuntu 24.04.5 LTS Server** (`0 MiB` GUI VRAM) + proprietary **NVIDIA `580.196.07` (CUDA 13.0)** + Persistence Mode | macOS ARM64 |
| **Inference Stack** | **100% Native** `/opt/llama-cpp/llama-server` (**`build-winner`**: `llama.cpp 5c9cd37` + native `sm_61` `61-real` + Skylake AVX2 + Track 1 Loop-Weighted MoE Cache + Track 2 Pascal `fattn-tile` DP4A; `b13597` backed up at `/opt/llama-cpp-b13597.bak`) + **`llama-swap v285`** (`http://ubuntu-gpu.local:8080/v1`) | **NVIDIA NOCA `v0.0.1`** + **OpenShell `v0.1.4`** (`noca router` `:8090` → `ubuntu-gpu.local:8080`) |

---

## Before vs. After Benchmarks (Baseline vs. Optimized)

All primary benchmarks were measured end-to-end from the Mac mini over Wi-Fi against `http://ubuntu-gpu.local:8080/v1` using [`benchmark_ubuntu_gpu.py`](benchmark_ubuntu_gpu.py) (temperature `0.0`, median of 3 warm runs + native vision PNG round-trip), followed by the bonus tuning sweep in [`benchmark_bonus_tuning.py`](benchmark_bonus_tuning.py). Raw JSON logs are included in [`results/`](results/).

| Model (All Native Vision + Tool Use) | Architecture / Size | Baseline ("as is") | Optimized (Round 1) | Final Deployed (Bonus Sweep) | Total Speedup | Warm TTFT | Vision PNG Run | Draft Accept Rate | Peak VRAM (of 8 GB) | GPU Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`** (`UD-Q4_K_M`) | 35B MoE (3B active) · 32.8 GB | 20.36 tok/s | 32.19 tok/s | **33.34 tok/s** *(33.53 peak)* | **+63.8%** | **0.234 s** | 16.5 s *(4.1s TTFT)* | **83.5–85.4%** (`dflash,ngram-cache`) | 7,667 MiB | 44.0 W |
| **`Gemma-4-26B-A4B-it`** *(heretic)* | 26B MoE (4B active) · 15.6 GB | 17.96 tok/s | **30.77 tok/s** | **30.77 tok/s** | **+71.3%** | **0.341 s** | **28.68 tok/s** *(8.0 s)* | **89.9%** (`draft-mtp`) | 7,867 MiB | 36.8 W |
| **`Inkling-2-Mini`** *(abliterated)* | 26.4B Looped MoE (5.4B eff.) · 16.4 GB | 8.80 tok/s | 17.95 tok/s | **19.49 tok/s** *(20.05 peak)* | **+121.5% (2.21×)** | **0.608 s** | **15.63 tok/s** *(7.6 s)* | **80.6%** (`draft-dspark` + `cpu-share 0.95`) | 7,781 MiB | 34.1 W |
| **`NemoChonk-Nano-95B-A7B`** *(ablit.)* | **95B MoE** (6.7B active) · 35.7 GB | 8.84 tok/s | 14.50 tok/s | **14.91 tok/s** *(15.16 peak)* | **+68.7%** | **0.381 s** | **14.27 tok/s** *(12.5 s)* | — (`moe-cache 2400` + `cpu-share 0.95`) | 7,347 MiB | 33.8–44.2 W |
| **`Muse-Glimmer-1.5-30B`** | 30B Dense · 14.6 GB | 2.33 tok/s | **3.17 tok/s** | **3.17 tok/s** | **+36.1%** | 3.177 s | 3.06 tok/s *(37.4 s)* | **59.4%** (`draft-dflash`) | 7,849 MiB | 33.3 W |

### Verified `qwen4-35b-a3b-abliterated` Smoke Test (`results/long_context.json`)
Sharing the base `mmproj-F16.gguf` and `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` draft model with the abliterated `UD-Q4_K_M` weights works cleanly out of the box:
- **Warm Text Decode:** **29.52 tok/s** (`0.245 s` TTFT, `21.72 tok/s` prompt, **61.7%** DFlash acceptance; cold first run `7.51 tok/s` while populating MoE LRU cache)
- **Native Vision PNG Test:** **7.57 tok/s** (`3.659 s` TTFT, `10.11 s` total, **59.3%** DFlash acceptance) — correctly identified `"The rectangle in the center is red."`
- Now also upgraded in [`configs/llama-swap.yaml`](configs/llama-swap.yaml) to stacked `--spec-type draft-dflash,ngram-cache`.

### Comparison vs. Base Apple M4 Mac mini (24 GB Unified Memory)
- **Apple M4 Mac mini (24 GB, MoEShift SSD streaming):** `Qwen4-35B-A3B` runs at **11.96 tok/s**. *(Dec 2026 update: with `Splash 1.9.1 + DFlash2`, the M4 jumps to **27.44 tok/s novel** on the exact same 33 GB `UD-Q4_K_M` — see the full head-to-head table below!)*
- **2016 GTX 1070 + 48 GB DDR4-2133 PC (`ubuntu-gpu`):** `Qwen4-35B-A3B` runs at **20.36 tok/s baseline → 32.19 tok/s (DFlash) → 33.34 tok/s (DFlash + ngram-cache)** (**2.79× faster than M4 MoEShift**) on warm repeats (**43.2 tok/s** on Track 3D), and **22.24 tok/s** on strictly novel prompts — all because 33 GB of MoE experts stay resident in 48 GB RAM while hot experts + attention + KV cache + DFlash run in the GTX 1070's 256 GB/s GDDR5 VRAM.

---

## Long-Context Benchmarks (4K / 8K / 14K Needle-in-a-Haystack + Multi-Turn KV Reuse)

Measured with [`benchmark_long_context.py`](benchmark_long_context.py) (synthetic Python codebase with a hidden audit needle in the middle, `temperature=0.0`, followed by a second turn checking warm KV-cache prefix reuse). Raw logs in [`results/long_context.json`](results/long_context.json) (plus the 10K Inkling check from [`results/bonus_tuning.json`](results/bonus_tuning.json)).

| Model & Config | Actual Prompt | Prefill (`pp`) | Decode (`tg`) | Cold TTFT | Needle | Warm Delta TTFT (`cache_n`) | Delta `tg` |
|---|---:|---:|---:|---:|:---:|---:|---:|
| **`Qwen4-35B-A3B`** (`dflash`) | 4,032 tok | 97.34 tok/s | 6.37 tok/s | 42.97 s | PASS | **2.61 s** (`4,028`) | 7.58 tok/s |
| **`Qwen4-35B-A3B`** (`dflash`) | 7,964 tok | 204.71 tok/s | 8.02 tok/s | 38.97 s | PASS | **6.63 s** (`7,960`) | 9.17 tok/s |
| **`Qwen4-35B-A3B`** (`dflash`) | 13,302 tok | 210.35 tok/s | 7.75 tok/s | 68.38 s | PASS | **3.26 s** (`13,298`) | 8.80 tok/s |
| **`Qwen4-35B-A3B`** (`dflash,ngram-cache`) | 7,966 tok | **224.18 tok/s** | **9.05 tok/s** | 37.60 s | PASS | **3.90 s** (`7,962`) | **11.88 tok/s** |
| **`Gemma-4-26B-A4B`** (`-ncmoe 20` + `mtp`) | 4,429 tok | **290.80 tok/s** | **26.87 tok/s** | 20.16 s | PASS | **6.93 s** (`4,429`) | 23.19 tok/s |
| **`Gemma-4-26B-A4B`** (`-ncmoe 20` + `mtp`) | 8,767 tok | **272.22 tok/s** | **26.43 tok/s** | 34.40 s | PASS | **2.11 s** (`8,767`) | 22.46 tok/s |
| **`Gemma-4-26B-A4B`** (`-ncmoe 20` + `mtp`) | 14,656 tok | **250.37 tok/s** | **24.48 tok/s** | 58.84 s | PASS | **2.92 s** (`14,656`) | **23.85 tok/s** |
| **`Inkling-2-Mini`** (`dspark` + `cpu-share 0.95`) | 10,077 tok | 141.25 tok/s | **19.93 tok/s** | 73.72 s | PASS | **5.74 s** (`10,073`) | **21.00 tok/s** |
| **`NemoChonk-Nano-95B`** (`moe-cache 2400`) | 3,809 tok | 130.34 tok/s | **13.18 tok/s** | 30.90 s | PASS | **1.95 s** (`3,805`) | **14.32 tok/s** |
| **`NemoChonk-Nano-95B`** (`moe-cache 2400`) | 6,194 tok | 133.92 tok/s | **13.25 tok/s** | 46.32 s | PASS | **1.70 s** (`6,190`) | **14.44 tok/s** |

**Key long-context takeaway:** Every model achieved **100% needle retrieval** across all tested depths, and KV-cache prefix reuse dropped multi-turn TTFT from **31–68 s** down to **1.7–3.9 s**. Most notably, **`Gemma-4-26B-A4B` (`-ncmoe 20` + `draft-mtp`) is the undisputed long-context king on 8 GB VRAM**, sustaining **250–291 tok/s prefill** and **24.5–26.9 tok/s decode** at **14,656 tokens** (`78–81%` MTP acceptance) — over **3× faster** on long-context decode than `Qwen4-35B-A3B` (`6.4–9.1 tok/s`), whose dynamic GPU MoE cache gets evicted by full-expert prefill and whose DFlash acceptance drops from ~72% to ~33% (partially recovered to `45.2–52.6%` / `11.88 tok/s` warm delta by stacking `ngram-cache`). Meanwhile, **`Inkling-2-Mini`** held **19.93–21.00 tok/s at 10,077 tokens** and **`NemoChonk-95B`** held **13.2–14.4 tok/s at 6,194 tokens** with virtually zero slowdown vs. short prompts!

---

## Custom `build-winner` (`5c9cd37` + Track 1 + Track 2) & Honest Novel-Prompt Benchmarks

To eliminate PTX overhead, optimize Pascal `sm_61` Flash Attention, and fix looped-MoE cache eviction, we built and deployed **`build-winner`** directly to `/opt/llama-cpp/` (original `b13597` backed up at `/opt/llama-cpp-b13597.bak`):
- **Native `61-real` + Skylake AVX2:** Compiled natively for Pascal `sm_61` and i5-6500 Skylake AVX2 (eliminating generic PTX JIT + dynamic CPU dispatch overhead).
- **Track 1 — Loop-Weighted MoE Cache Priority (`src/llama-moe-cache.cpp`):** Prioritizes recurrent middle-loop experts on looped MoE architectures (`Inkling-2-Mini`: verified verbatim `MoE cache loop priority enabled for 20 layers on CUDA0`), pushing 10K decode from `20.26` → **`21.42 tok/s`** (`results/track4_1_2_gpu_eval.json`).
- **Track 2 — Pascal `sm_61` `fattn-tile` DP4A (`ggml/src/ggml-cuda/fattn-tile.cuh`):** Accelerates Flash Attention on Pascal GPUs without Tensor Cores, pushing warm `Qwen4-35B-A3B` decode to **`40.64 tok/s`** (`41.82 peak`, vs `33.04` on prebuilt `b13597`) and `Gemma-4-26B` 8.7K prefill to **`327.94 tok/s`** (+20.5% over `b13597`!).

### 100% Honest Never-Repeated Novel-Prompt Suite (`-lm auto` vs `-lm none` vs `-ncmoe 33`)

Warm-repeat benchmarks can overstate dynamic MoE-cache models (`Qwen4-35B-A3B` hits `40.6 tok/s` repeating the same prompt because its hot experts stay pinned in VRAM). To measure **true real-world throughput**, [`benchmark_novel_winner.py`](benchmark_novel_winner.py) runs **3 completely distinct coding/reasoning prompts** (*Python interval merger*, *PostgreSQL rolling 7-day DAU window function*, *Python `asyncio` rate-limited worker pool with graceful `SIGINT` shutdown*) — **NEVER repeating a prompt** — followed by an 8K/6K needle-in-a-haystack + warm KV-delta turn ([`results/novel_prompt_winner.json`](results/novel_prompt_winner.json)):

| Model & Arm (`build-winner`) | Key Flags | P1 Intervals | P2 SQL 7d DAU | P3 Asyncio Pool | **Novel Mean** | **Novel Median** | Long-Ctx Prefill (`pp`) | Long-Ctx Decode (`tg`) | Warm Delta (`tg` / TTFT) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen4-35B-A3B`** (Arm A) | `--moe-cache-mib 4000 -lm auto` + `dflash` | 19.14 | 6.32 | 6.60 | 10.69 | 6.60 | 229.78 *(8K)* | 5.38 | 8.03 / 1.86s | Baseline |
| **`Qwen4-35B-A3B`** (Arm B) | `--moe-cache-mib 4000 -lm none` + `dflash` | 9.44 | 6.59 | 6.89 | 7.64 | 6.89 | 166.27 *(8K)* | 5.48 | 7.90 / 2.10s | No ngram hurts |
| **`Qwen4-35B-A3B`** (Arm C) | `-ncmoe 33 -lm none` + `dflash` | 17.38 | 6.46 | 4.70 | 9.51 | 6.46 | **295.78** *(8K)* | 6.79 | 2.59 / 1.52s | Fast `pp`, slower `tg` |
| **`Qwen4-35B-A3B`** (Arm E) | `--moe-cache-mib 4000 -lm auto` + `dflash,ngram` | 8.16 | 5.94 | 5.29 | 6.46 | 5.94 | 144.36 *(8K)* | 8.05 | 10.69 / 2.29s | No in-graph cache |
| **`Qwen4-35B-A3B`** (**Arm D — Deployed**) | **`--moe-cache-mib 4000 -lm none` + `dflash,ngram`** | **23.20** | **9.35** | **8.08** | **13.54** | **9.35** | **285.71** *(8K)* | **14.50** | **14.90 / 1.36s** | **STRICT WINNER (+110% vs Arm E!)** |
| **`Gemma-4-26B-A4B`** (**Deployed**) | **`-ncmoe 20 -lm none` + `draft-mtp`** | **29.43** | **27.22** | **27.75** | **28.13** | **27.75** | **327.94** *(8.7K)* | **23.91** | 17.45 / 1.77s | **NOVEL-PROMPT KING** |
| **`Inkling-2-Mini`** (`-lm none`) | `--moe-cache-mib 3600 --moe-cache-cpu-share 0.95 -lm none` + `dspark` | 18.08 | 15.64 | 19.58 | 17.77 | 18.08 | 173.17 *(10K)* | 10.35 | 3.91 / 3.03s | **10K regressed (-50%)** |
| **`Inkling-2-Mini`** (**Deployed**) | **`--moe-cache-mib 3600 --moe-cache-cpu-share 0.95 -lm auto` + `dspark`** | **17.41** | **19.08** | **18.82** | **18.44** | **18.82** | 148.01 *(10K)* | **20.63** | **18.48 / 3.50s** | **STRICT WINNER (Track 1 Loop)** |
| **`NemoChonk-95B`** (`-lm none`) | `--moe-cache-mib 2400 --moe-cache-cpu-share 0.95 -lm none` | 3.81 | 3.87 | 3.96 | 3.88 | 3.87 | 160.92 *(5.7K)* | 5.24 | 1.82 / 2.26s | **CATASTROPHIC TRAP (-72%!)** |
| **`NemoChonk-95B`** (**Deployed**) | **`--moe-cache-mib 2400 --moe-cache-cpu-share 0.95 -lm auto`** | **13.05** | **14.12** | **14.90** | **14.02** | **14.12** | 134.32 *(5.7K)* | **13.44** | **14.18 / 2.80s** | **STRICT WINNER (3.61× faster!)** |

> **Why `-lm none` doubles `Qwen4` (+110% novel / +80% 8K) yet destroys `NemoChonk` (-72%) & `Inkling` 10K (-50%):**
> Verified with `-lv 4` logs and `perf`/`vmstat` profiling: `-lm none` disables `mmap` and allocates host MoE weights in pinned `CUDA_Host` memory (`19,549 MiB` for Qwen4, `33,240 MiB` for NemoChonk), unlocking **in-graph MoE cache lookup & fill**. When `libggml-cpu.so` linked GNU OpenMP (`GOMP_SPINCOUNT=300000`), spinning OpenMP barriers wasted **33.5–34.7%** of CPU cycles and suffered **28,351 involuntary context switches** whenever `kcompactd0` woke up under heavy `CUDA_Host` pinning + `--moe-cache-cpu-share 0.95` on a 4-core CPU. **Fix (deployed in Track 3 below):** rebuild with **`-DGGML_OPENMP=OFF`** (zero `libgomp`, native `ggml_threadpool`) + emit `OMP_WAIT_POLICY=PASSIVE` & `GOMP_SPINCOUNT=0`, and use `-lm none --moe-cache-cpu-share 0.0` on 95B `NemoChonk` (jumping to **16.40 tok/s**!).

---

## Track 3 Upgrade (`15dd768` + `GGML_OPENMP=OFF` + `3A/3C/3D`) & 8 GB Uncensored `Muse-Glimmer-1.5`

Deployed to `/opt/llama-cpp` after passing **10,685 / 10,685 CUDA unit tests** (`MUL_MAT` 3,679, `MUL_MAT_ID` 1,761, `FLASH_ATTN_EXT` 4,891, `LIGHTNING_INDEXER` 292, `SWIGLU` 36, `test-moe-cache-ops` 26; 0 compiler warnings, zero `libgomp`). Raw captures in [`results/track3_and_muse8gb_eval.json`](results/track3_and_muse8gb_eval.json) and [`results/track3d_cache_fill_eval.json`](results/track3d_cache_fill_eval.json):

| Model (Deployed in `configs/llama-swap.yaml`) | New Deployed Result (`build-track3d` + `GGML_OPENMP=OFF`) | Key Gain vs. Prior `build-winner` |
|---|---|---|
| **`Qwen4-35B-A3B`** (`cache 4000 -lm none + dflash,ngram`) | **22.24 tok/s novel mean** (`27.20 / 20.06 / 19.46`), **283.2 pp / 18.46 tg @ 4K**, **284.4 pp / 19.41 tg @ 8K**, **43.2 warm repeat** | Track 3C eliminated `kv_rows` CPU FA fallback (**+117% 4K pp**, TTFT `31.7s → 14.6s`); Track 3D streaming `__ldcs`/`__stcs` `cache_fill` added another **+3.4%–8.1%** decode |
| **`Inkling-2-Mini`** (`cache 3600 cs=0.95 -lm none + dspark`) | **19.40 tok/s novel**, **21.83 tok/s @ 8K** | Eliminated `-lm none` OpenMP contention collapse; new all-time record |
| **`NemoChonk-95B-A7B`** (`cache 2400 cs=0.0 -lm none`) | **16.40–16.42 tok/s novel**, **159.1 pp / 15.37 tg @ 6K** | **+17.8%** over prior best (`14.02 → 16.42 tok/s` all-time 95B record on GTX 1070!) |
| **`Muse-Glimmer-1.5-30B-Uncensored`** (`RCO-7460M-IQ2_XXS_RXS`, 6.95 GiB) | **9.97–10.16 tok/s novel**, **53/53 layers 100% in 8 GB VRAM** even at **32K ctx** (`7,345 MiB`), 100% needle, 4/4 coding tests, zero refusals | **3.2× faster** than 14.6 GB Q4 (`3.17 tok/s`) with 847 MiB free VRAM at 32K context |

---

## Track 4: Pascal `sm_61` `IQ2/IQ3/Q2_0` CUDA Kernel Hill-Climb (`+95.5%` Muse-Glimmer, `+176%` `Q2_0`)

A single-file patch to `ggml/src/ggml-cuda/mmvq.cu` (`+327/-56` lines, **0 register spills**, **`3,679/3,679` `MUL_MAT` + `1,761/1,761` `MUL_MAT_ID` = `5,440/5,440` CUDA tests PASS**) deployed to `/opt/llama-cpp` (`0 MiB` idle VRAM, backup at `/opt/llama-cpp.pre-track4.bak`). Raw capture: [`results/pascal_iq2_kernel_hillclimb_gtx1070.json`](results/pascal_iq2_kernel_hillclimb_gtx1070.json) · chart: [`charts/chart9_pascal_track4_kernel_hillclimb.png`](charts/chart9_pascal_track4_kernel_hillclimb.png).

**What changed:** Profiling `Muse-Glimmer-1.5` (`7.45 GB` weights, `29.78 tok/s` RO ceiling) showed `90.5%` of decode time sat in `IQ2/IQ3` `M=1` `MUL_MAT` kernels bound by L1/TEX LUT-scatter + `rpb=1`, not ALU. Combining **shared-memory LUT staging** (`1–8 KB`), **PRMT `iq_sign_grid`**, **per-quant optimal Pascal `nwarps` (`1` warp with `__syncwarp` or `2` warps) at `rpb=4`**, **IQ4 PRMT**, and a cold `#pragma unroll 1` tail delivered massive `M=1` wins while preserving `Q4_K` codegen (`209.25 → 208.74 µs`, `56` regs, `0` spills):

| Quant (`4096×14336`, `M=1`) | Baseline µs | Track 4 µs | Speedup | Effective BW (of `221.7 GB/s` RO) | Regs / Smem / Spills |
|---|---:|---:|---:|---:|---:|
| **`Q2_0`** | 406.08 | **147.03** | **`+176.2%`** | `112.4 GB/s` (`50.7%`) | `61` / `512 B` / `0` |
| **`IQ2_XXS`** | 187.74 | **94.81** | **`+98.0%`** | `159.7 GB/s` (`72.0%`) | `72` / `2 KB` / `0` |
| **`IQ3_S`** | 273.65 | **140.18** | **`+95.2%`** | `180.0 GB/s` (`81.2%`) | `93` / `2 KB` / `0` |
| **`IQ3_XXS`** | 242.37 | **124.58** | **`+94.5%`** | **`180.4 GB/s` (`81.4%`)** | `74` / `1.5 KB` / `0` |
| **`IQ2_XS`** | 200.64 | **105.62** | **`+90.0%`** | `160.7 GB/s` (`72.5%`) | `77` / `4 KB` / `0` |
| **`IQ2_S`** | 209.58 | **111.19** | **`+88.5%`** | `169.2 GB/s` (`76.3%`) | `79` / `8.5 KB` / `0` |
| **`IQ4_XS`** | 478.88 | **339.45** | **`+41.1%`** | — | `72` / `512 B` / `0` |
| **`IQ4_NL`** | 446.70 | **322.42** | **`+38.5%`** | — | `56` / `512 B` / `0` |

**End-to-End Novel-Prompt A/B (`ctl-a → cand → ctl-b`):**

| Model (100% VRAM / Upstream `llama.cpp`) | Control A / B | Track 4 `cand` | Gain vs. Ctl Mean | Coding (10/10) |
|---|---:|---:|---:|---|
| **`Muse-Glimmer-1.5-30B-Uncensored`** (`IQ2_XXS_RXS`) | `10.11` / `9.70 tok/s` | **`19.35 tok/s`** *(`tg64`: `10.58 → 20.55`, `+94.2%`)* | **`+95.5%` (`6.1×` vs Day 1 Q4 `3.17`!)** | **PASS (`18.81 tok/s`)** |
| **`Gemma-4-26B-A4B-Heretic`** (`IQ2_S`) | `53.44` / `56.62 tok/s` | **`59.03 tok/s`** *(peak **`61.73`**)* | **`+7.3%`** | — |
| **`Inkling-2-Mini`** (`IQ2_S`, looped MoE) | `29.89` / `29.90 tok/s` | **`29.91 tok/s`** | `+0.1%` *(no regression)* | **PASS (`36.03 tok/s`)** |

### Final Super-Build (`tandem.cpp` v0.7.3 + `inkling2_loop` Fix + Track 4 `mmvq.cu`) & Honest `PolyStrata` `DENSE_F32` Finding

Deployed live to `/opt/tandem-cpp` (backup at `/opt/tandem-cpp.pre-fix.bak`, `RUNPATH=$ORIGIN`, `test-backend-sched` `CUDA0` PASS), combining `ewhacc/tandem.cpp` `v0.7.3` (`24fcb784`), all 4 `inkling2_loop` bug fixes (`tandem_v073_inkling2_fix.patch`), and the Track 4 Pascal `sm_61` `mmvq.cu` port (preserving `skip_pair`). Raw capture: [`results/pascal_pr_verifications_gtx1070.json`](results/pascal_pr_verifications_gtx1070.json).

| Model & Quant (`tandem.cpp` Super-Build) | Stock `v0.7.3` Novel | Super-Build Novel Mean (Peak) | 8K Needle (`pp` / `tg` · Warm Δ) | Coding (10/10) | Peak VRAM | Key Win / Fix |
|---|---:|---:|---:|---:|---:|---|
| **`Gemma-4-26B-A4B-Heretic`** (`IQ2_S` + MTP) | `59.82 tok/s` | **`62.32 tok/s`** (**`67.89`** peak, **`+4.2%`**) | **`501.21 pp` / `54.79 tg`** *(PASS)* · `49.1` Δ | **PASS (`62.58 tg`)** | `8,003 MiB` | Track 4 `IQ2_S` `mmvq.cu` speedup across short & 8K |
| **`Qwen4-35B-A3B`** (`IQ3_XXS` + Embedded Dec 7 MTP) | `30.62 tok/s` | **`39.81 tok/s`** (**`43.72`** peak, **`+30.0%`**) | **`497.80 pp` / `42.18 tg`** *(PASS)* · `37.5` Δ | **PASS (`41.31 tg`)** | **`7,687 MiB`** | Biggest Track 4 end-to-end gain (`+30.0%` vs stock) |
| **`Inkling-2-Mini`** (`IQ2_S` **SOLO**) | *empty output / 0/10* | **`32.85 tok/s`** (`33.15` peak; fix-only `28.05`) | **`242.95 pp` / `30.14 tg`** *(PASS)* · `30.3` Δ | **PASS (`32.75 tg`)** | `7,837 MiB` | **Solo beats DSpark** (`31.21 tok/s`!); compute buf **`4,228 → 296.5 MiB` (14.3× smaller)**, host experts **`14,747 → 6,900.2 MiB`** |
| **`Inkling-2-Mini`** (`IQ2_S` + `draft-dspark`) | *CUDA illegal mem access* | **`31.21 tok/s`** (`33.81` peak; fix-only `30.31`) | `227.13 pp` / `29.86 tg` *(PASS)* · `33.6` Δ | **PASS (`29.30 tg`)** | `7,733 MiB` | Crash eliminated (`+3.0%` vs fix-only) |

*Note:* All 4 `inkling2_loop` regressions in stock `tandem.cpp v0.7.3` were resolved — bogus `4,228 → 296.5 MiB` compute buffer (`296.6 MiB` with DSpark), miscounted `14,747 → 6,900.2 MiB` host experts, empty solo output (`0/10` → 8K Needle + `10/10` coding PASS), and DSpark illegal memory access (now crash-free).

**Honest negative finding — `PolyStrata` `STRATA_DENSE_F32=1` in `strata-poly` (`PR held`):** `polystrata_strata_poly_dense_f32.patch` passed `poly_mmq_paths_test` (`RMS 7.44e-07`, `+0 MiB` VRAM, notice fired on all 3 models), **but** zero-extra-VRAM tiling splits dense prompt GEMMs into 16–32 small `cublasSgemm` calls and re-widens `X` per tile, yielding flat-to-negative end-to-end prefill: **`-0.3%` to `+0.6%`** on RAM-warm `Qwen4-35B IQ3_XXS` (`512–4096`), **`-2.1%`** warm on `Inkling-2-Mini IQ2_S`, and **`-3.8%` to `-7.4%`** on `Gemma-4-26B IQ2_S` (`--kv int8` 8K server: `319.9 → 296.2 pp`). Kept `/opt/polystrata` untouched and reverted the source patch cleanly. *Bonus verified:* **`Gemma-4-26B --kv int8`** fits 8K cleanly on `strata-poly` (`7,873 MiB` peak) at **`22.07 tok/s` novel / `319.9 pp` / `20.4 tg` @ 8K** (8K Needle + `10/10` coding PASS).

---

## Apple M4 Metal 4 Clean-Room INT4 Kernel Hill-Climb

Measured on Apple M4 (10-core GPU, 24 GB Unified Memory, macOS `26.5.2`, `MTLLanguageVersion4_0`, `B=8` P0-locked GPU timestamps, affine `uint4` group-64) — **`410/410` full-shape `fp64` checks PASS** (worst peak-rel err `7.23e-4`, worst L2-rel err `4.69e-4`, zero NaN/Inf) and **`15/15` interleaved `ctl-a → cand → ctl-b` transitions won** on both min and median. Measured ceilings: **`102.28 GB/s` RO read BW** and **`3.71 TFLOPS` FP16 MPS GEMM**. Raw capture: [`results/m4_metal4_kernel_hillclimb.json`](results/m4_metal4_kernel_hillclimb.json).

| Workload (`5120×15360` MLP / Fused SwiGLU) | Winning Kernel | Best Latency / Rate | % of Real M4 Ceiling | vs. Naive / Prior |
|---|---|---:|---:|---|
| **`M=1` Decode** (Fused MLP Block) | Bit-lift `0x6400/0x5400` + deferred scale | `1.460 ms` / **`91.0 GB/s`** | **`88.9%`** of `102.3 GB/s` RO | **`1.30×` vs naive** (`1.894 → 1.460 ms`) |
| **`M=8` Verify** (Fused Gate+Up+SwiGLU) | Metal 4 `matmul2d` `cooperative_tensor` | `0.939 ms` / **`89.5–94.6 GB/s`** | **`87.5–92.5%`** of RO BW | **`+31.5%` vs fused `simdgroup_half8x8`** (`4.32×` MLP) |
| **`M=16` Verify** (Fused Gate+Up+SwiGLU) | Metal 4 `matmul2d` `cooperative_tensor` | `1.585 ms` / **`3.18 TFLOPS`** | **`85.6%`** of `3.71 TF` FP16 peak | **`+11.9%` vs `simdgroup_half8x8`** (`5.51×` MLP) |

*Honest negative finding:* Single-projection `M=8` Metal 4 `matmul2d` (`0.624–0.656 ms`) was `12–19%` slower than lock-free `simdgroup_half8x8` (`0.506–0.575 ms`) due to tile setup overhead at small `M=8`; fusing Gate+Up+SwiGLU (or running `M=16`) amortized setup and let Metal 4 `matmul2d` win decisively.

---

## Apple M4 Mac mini: `oMLX 0.8.9` vs. `Splash 1.9.1`

Benchmarked on the same 3 novel coding prompts (`temp=0`, `max_tokens=160`), 2- and 4-stream concurrent batches (unique salt tags), and a ~4K–5K prefix cache + full restart SSD restore test. Raw capture: [`results/m4_omlx_089_bench.json`](results/m4_omlx_089_bench.json).

| Engine & Model | 1-Stream Novel `tg` | 2-Stream Decode | 4-Stream Decode | 4K–5K Prefix Cache (Cold → Warm / Post-Restart SSD) |
|---|---:|---:|---:|---|
| **`oMLX 0.8.9` Native MLX** (`Qwen2.5-Coder-3B-4bit`, cold JIT) | `30.23 tok/s` *(`46.40` warm)* | **`85.02 tok/s`** *(`1.83×` vs warm 1s)* | **`125.84 tok/s`** *(`2.71×` vs warm 1s)* | `7.80 s → 0.82 s` (**`9.6×` warm**) / **`0.81 s` (`9.6×` SSD)** |
| **`Splash 1.9.1`** (`Inkling-2-Mini-UD-IQ3_XXS`, RAM-resident) | `30.47 tok/s` | `31.29 tok/s` | `34.63 tok/s` | `17.47 s → 0.65 s` (**`26.8×` warm**) / **`0.68 s` (`25.9×` SSD)** |
| **`oMLX 0.8.9` → Splash** (`Inkling`, **default `guard balanced`**) | `13.14 tok/s` *(throttled!)* | `10.65 tok/s` | `9.39 tok/s` | `19.25 s → 4.80 s` (`4.0×` warm) / `6.18 s` (`3.1×` SSD) |
| **`oMLX 0.8.9` → Splash** (`Inkling`, **`--memory-guard off`**) | **`38.11 tok/s`** | **`33.70 tok/s`** | `28.87 tok/s` | `24.16 s → 1.12 s` (`21.7×` warm) / **`0.65 s` (`37.2×` SSD)** |
| **`oMLX 0.8.9` → Splash** (`Qwen4-35B-Q4_K_M`, default guard) | `7.65 tok/s` *(throttled!)* | `7.16 tok/s` | — | `9.21 s → 3.68 s` (`2.5×` warm) / `3.87 s` (`2.4×` SSD) |

**Key takeaway & honest GGUF footgun:** On **native MLX**, `oMLX 0.8.9` delivers genuine continuous batching (**`1.83×` 2-stream**, **`2.71×` 4-stream**) and **`9.6×`** post-restart SSD prefix caching. On **GGUF models**, raw `Splash 1.9.1 --persistent-cache` already gives **`26×` SSD prefix caching** (`17.47 s → 0.68 s`), and **oMLX's default `--memory-guard balanced` throttles 24 GB Macs by `2.9×–3.6×`** (`13.14` vs `38.11 tok/s` on `Inkling`; `7.65` vs `27.44 tok/s` on `Qwen4-35B`) unless `--memory-guard off` is explicitly passed.

---

## Wave 3: `PolyStrata` (`strata-poly` `sm_61`) — `46.03 tok/s` on 35B Qwen4 & The 4-Engine Pascal Showdown

Building [`simplexai-labs/PolyStrata`](https://github.com/simplexai-labs/PolyStrata) `v0.1.66` (`a6dad14`, `-DSTRATA_EXPERIMENTAL_SM60=ON`, CUDA 12.8 `sm_61`) into `/opt/polystrata` shattered our 35B novel-decode ceiling on a 2016 GTX 1070 8 GB — **reaching `46.03 tok/s` novel mean (`40.9–52.0 tok/s`!) on `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`**, while proving **no single engine wins every model on Pascal**. Raw capture: [`results/polystrata_wave3_gtx1070.json`](results/polystrata_wave3_gtx1070.json) · chart: [`charts/chart8_four_engine_showdown.png`](charts/chart8_four_engine_showdown.png).

| Model & Quant (`PolyStrata` `strata-poly` v0.1.66) | Novel Mean `tg` (vs. Best Prior) | 8K Needle (`pp` / `tg` · Warm Δ) | Coding (10/10) | VRAM (decode / peak) | Verdict |
|---|---:|---:|---:|---:|---|
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`** *(PLE 100% RAM)* | **`46.03 tok/s`** *(`40.9–52.0`; **+50.3%** vs `tandem.cpp` MTP `30.62`, **+42.6%** vs DFlash `32.29`, **+107%** vs T3D `22.24`!)* | `257.9 pp` / `30.5 tg` *(`f32=1`: `32.6 tg`)* · `22.4` warm Δ | **PASS (`39.0 tg`)** | `7,916` / `7,950 MiB` | **NEW 35B DECODE CROWN** (`qwen4-fast` @ 16K: `35.4 tg`) |
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`** *(cold HDD PLE)* | `11.77 tok/s` *(`8.5–16.5`, **-74%**)* | `245.6 pp` / `10.3 tg` · `8.3` warm Δ | PASS (`13.1 tg`) | `7,916` / `7,940 MiB` | **HDD footgun:** prewarm shard 2 into RAM! |
| **`Qwen4-35B-A3B-UD-Q4_K_M`** | `6.50 tok/s` *(`6.0–7.3`)* | `136.8 pp` / `8.7 tg` · `11.4` warm Δ | PASS (`14.1 tg`) | `7,932` / `7,968 MiB` | **Negative:** only `23.8%` experts (`2,496/10,496`) fit in 8 GB |
| **`Gemma-4-26B-A4B-Heretic-IQ2_S`** *(FP16 KV only)* | `21.97 tok/s` *(`20.5–23.8`, **-63.3%** / `2.7×` slower vs `tandem.cpp` `59.82`)* | `311.7 pp` / `19.0 tg` · `17.1` warm Δ | PASS (`19.8 tg`) | `7,922 MiB` | **Negative:** `--kv q8_0` unsupported on `gemma4` |
| **`Inkling-2-Mini-IQ2_S`** *(DSpark / solo)* | `7.63 tok/s` DSpark / `10.13 tok/s` solo *(**3.9×` slower** vs Track 3D `29.83`)* | `155.2 pp` / `7.8 tg` *(solo: `9.8 tg`)* | PASS (`7.7` / `10.0`) | `8,008` / `7,908 MiB` | **Negative:** `98.6%` cache hit, but `WIDE_MMA` needs `sm_80+` |

**Key Engineering Findings from Wave 3:**
- **Spinning-HDD PLE Footgun (`46.03 → 11.77 tok/s`):** Without prewarming `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`'s 10.73 GiB PLE shard into RAM page cache (`MADV_RANDOM` mmap), decode collapses **-74%** on a 2 TB HDD. Running `cat shard2 > /dev/null` restores 100% RAM residency and full **`46.03 tok/s`** — wired directly into `/opt/polystrata/run-qwen4-iq3xxs.sh` (live 16K `llama-swap` smoke-verified at `7,829 MiB` VRAM, `0 MiB` idle).
- **Forensic `gemm_f32_parity` + `STRATA_DENSE_F32=1` Finding:** `gemm_f32_parity` passed **5,201 / 5,201 bitwise equal** on CUDA 12.8 `sm_61` at up to **1.59× faster** than FP16 cuBLAS (`gdn_qkv T=2048`: `35.02 → 21.98 ms`). However, symbol inspection + controlled A/B runs (`46.03` vs `43.90` on Qwen4, `21.97` vs `21.97` on Gemma-4) prove `STRATA_DENSE_F32=1` is currently wired **only in `strata` (Flash-Next)**, not `strata-poly`.

### 4-Engine Production `llama-swap.yaml` Routing Summary

| Production Engine | Routed Model(s) / Alias | Headline Verified GTX 1070 Performance | Why This Engine Wins |
|---|---|---|---|
| **`PolyStrata` `strata-poly` v0.1.66** | `qwen4-35b-a3b-polystrata` (`qwen4-fast`) | **`46.03 tok/s`** novel (`40.9–52.0`), `39.0` coding, `10/10` | Fastest 35B decode on Pascal once 10.73 GiB PLE shard is RAM-prewarmed |
| **`tandem.cpp` v0.7.3** | `gemma-4-26b-a4b-tandem` (`gemma4-tandem`), `qwen4-35b-a3b-gsq-rco`, `qwen4-35b-a3b` | **`59.82 tok/s`** 26B (`60.61` live) · **`500.7 pp / 39.6 tg`** @ 8K 35B *(DF: `568.5 pp`)* | VMM slot lending, `q8_0` KV on Gemma-4, ~2× faster 8K prefill + `mmproj` vision |
| **Track 3D `/opt/llama-cpp`** | `inkling-2-mini`, `nemochonk-nano-95b-a7b`, `muse-glimmer-1.5-uncensored` | **`29.83 / 32.38 tok/s`** Inkling · **`16.40 tok/s`** 95B · **`10.16 tok/s`** Muse | Best looped-MoE (`DSpark` + Track 1), 95B (`GGML_OPENMP=OFF`), & 8 GB dense |
| **`/opt/llama-cpp-loyal6gb`** | `loyal-6gb` (26.9B dense `TQ1_0`) | **`6.70 tok/s`** novel, `6.5–7.4 GiB` VRAM up to 32K, `10/10` code | Explicit-post Hadamard patch keeps 26.9B dense 100% in 8 GB VRAM |

---

## Wave 2: `tandem.cpp` v0.7.3 on GTX 1070 — Breaking 60 tok/s on 26B & 500 pp / 39.6 tg @ 8K on 35B!

Building [`ewhacc/tandem.cpp`](https://github.com/ewhacc/tandem.cpp) `v0.7.3` (`24fcb784`, Pascal `sm_61` `61-real`, `GGML_OPENMP=OFF`, CUDA 12.8) into `/opt/tandem-cpp` unlocked **VMM slot lending** (reusing MoE cache banks for prompt compute buffers) and **embedded Dec 7 Qwen4 MTP** (`fp: 9181cb8636906810`, 0 extra draft model VRAM) — smashing every prior GTX 1070 record on **never-repeated 3-prompt novel coding benchmarks (`temp=0.0`, `max_tokens=256`), 100% 8K needle retrieval, and 10/10 `merge_intervals` unit tests**. Raw capture: [`results/tandem_v073_wave2_gtx1070.json`](results/tandem_v073_wave2_gtx1070.json) · chart: [`charts/chart7_tandem_v073_records.png`](charts/chart7_tandem_v073_records.png).

| Model & Quant (`tandem.cpp` v0.7.3) | Key Config | Novel Mean `tg` (vs. Prior Best) | 8K Needle (`pp` / `tg` · Warm Δ) | Coding (10/10) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| **`Gemma-4-26B-A4B-Heretic-IQ2_S`** + MTP | `--moe-cache-mib 4600 -ub 512`, `LLAMA_MOE_UBATCH=0` | **`59.82 tok/s`** *(**+9.0%** vs W1 `54.86`; **`60.61` live** via `llama-swap`!)* | **`477.63 pp` / `52.11 tg`** · **`50.02` warm Δ (+21.0%)** | **`62.37 tok/s`** | `7,997 MiB` |
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`** + Embedded Dec 7 MTP | `--moe-cache-mib auto`, VMM slot lending, 0 draft VRAM | **`30.62 tok/s`** *(**+97.2%** vs W1 `15.53`; **`31.42`** on `Q3_K_XXS`!)* | **`500.68 pp` / `39.63 tg`** *(**+104%** vs T3D `19.41`; **1.91×** M4 Splash `20.76`!)* | **`41.50 tok/s`** *(Q3K: `42.40`)* | **`7,689 MiB`** |
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`** + `draft-dflash` | `--moe-cache-mib auto`, 219 MiB DFlash | **`32.29 tok/s`** *(**+107.9%** vs W1 `15.53`)* | **`568.48 pp`** *(beats M4 Splash `470.5` by **+20.8%**!)* / `28.45 tg` | `41.25 tok/s` | `7,987 MiB` |
| **`Qwen4-35B-A3B-UD-Q4_K_M`** + Embedded Dec 7 MTP | `--moe-cache-mib auto`, VMM slot lending | **`24.20 tok/s`** *(**+8.8%** vs T3D `22.24`; **`29.88`** w/ DFlash)* | **`491.72 pp` (+72.9%) / `22.09 tg`** (+13.8%) · `19.42` warm Δ | **`31.17 tok/s`** | **`7,639 MiB`** |

*Note:* On `Q3_K_XXS` (`arm1c`), the 8K needle passed at an even stricter **`7,962` tokens** (`514.49 pp / 29.32 tg`). All three `tandem.cpp` production entries (`gemma-4-26b-a4b-tandem`, `qwen4-35b-a3b-gsq-rco`, `qwen4-35b-a3b`) were also smoke-verified live at **16K context with `mmproj`** (`0 MiB` idle VRAM when unloaded): **`60.61`**, **`27.37`**, and **`22.55 tok/s`**.

**Honest Negative Findings & Hybrid-Engine Routing:**
- **`Inkling-2-Mini` (`inkling2_loop`) is broken on `tandem.cpp` v0.7.3:** Allocates a bogus `4,228 MiB` compute buffer (miscounting looped experts as `14,747 MiB`), crashes with CUDA illegal memory access under `draft-dspark`, and emits empty strings / **0/10 coding** without a draft. → **Keep `inkling-2-mini` on Track 3D `/opt/llama-cpp`** (`29.83` novel / `32.38` @ 8K).
- **`UD-Q4_K_M` + `draft-dflash,ngram-cache` fails on `tandem.cpp` v0.7.3:** OOMs in `mmvq.cu:2166` with `--moe-cache-mib auto` and triggers `server-context.cpp:4478` assertion with explicit `--moe-cache-mib 3400`. Embedded Dec 7 MTP avoids DFlash completely, saves VRAM, and beats Track 3D across every metric.
- **Production `llama-swap.yaml` routes each model to its empirically best engine:** `/opt/tandem-cpp` for `qwen4-35b-a3b`, `qwen4-35b-a3b-gsq-rco`, and `gemma-4-26b-a4b-tandem`; `/opt/llama-cpp` (Track 3D) for `inkling-2-mini`, `gemma-4-26b-a4b`, `qwen4-35b-a3b-abliterated`, `nemochonk-nano-95b-a7b`, `muse-glimmer-1.5-30b`, and `muse-glimmer-1.5-uncensored`; and `/opt/llama-cpp-loyal6gb` for `loyal-6gb`.

---

## Wave 1: GSQ-RCO Mixed-Precision Breakthrough (Up to `54.86 tok/s` on a 2016 GTX 1070!)

Pairing **`ISTA-DASLab` GSQ-RCO** importance-calibrated mixed-precision GGUFs (SHA-256 & pure GGUFv3 audited) with our **Track 3D** CUDA in-graph MoE cache (`blocks=2`, `GGML_OPENMP=OFF`) and **Dec 7 MTP / DSpark** pushed a 2016 GTX 1070 8 GB far past every prior Q4 record — **all strictly sequential, never-repeated 3-prompt novel means (`temp=0.0`, `max_tokens=256`), 100% 8K needle retrieval, and 10/10 `merge_intervals` coding checks**. Raw capture: [`results/gsq_rco_wave1_gtx1070.json`](results/gsq_rco_wave1_gtx1070.json) · chart: [`charts/chart6_gsq_rco_breakthrough.png`](charts/chart6_gsq_rco_breakthrough.png).

| Model & GSQ-RCO Quant (Size) | Winning Track 3D Config | Novel Mean `tg` (vs. Prior Q4) | 8K Needle (`pp` / `tg` · Accept) | Peak VRAM | Quality & Honest Caveats |
|---|---|---:|---:|---:|---|
| **`Gemma-4-26B-A4B-Heretic-ARA-GSQ-RCO`** (`IQ2_S`, `8.09 GiB`) | `--moe-cache-mib 4800 --moe-cache-cpu-share 0.95 -lm none` + `draft-mtp` | **`54.86 tok/s`** *(**+95.0%** vs `28.13` Q4!)* | `7,537 tok`: **`443.76 pp` / `52.93 tg`** *(89.1% acc, warm `41.35`)* | `8,041 MiB` | **100% needle, 10/10 code @ `57.45 tok/s`** (`enable_thinking=false`). *Caveat: greedy `temp=0.0` thinking enters a repetitive self-verification loop after writing 10/10 code — pass `enable_thinking=false` or non-zero temperature.* |
| **`Inkling-2-Mini-GSQ-RCO`** (`IQ2_S`, `8.36 GiB`) | `--moe-cache-mib 5400 --moe-cache-cpu-share 0.95 -lm none` + `draft-dspark` | **`29.83 tok/s`** *(r1) / `28.57` (r2) (**+47–54%** vs `19.40` Q4!)* | `6,879 tok`: **`246.15 pp` / `32.38 tg`** *(**+48.3%**, 70.9% acc, warm `32.22`)* | `7,967 MiB` | **100% needle, 10/10 code @ `31.49 tok/s`** (`2048 max_tokens`, no input mutation). |
| **`Qwen4-35B-A3B-GSQ-RCO`** (`IQ3_XXS`, `14.47 GiB` + shard-2 symlink) | `--moe-cache-mib 4600 -lm none` + **embedded Dec 7 `draft-mtp`** *(0 extra draft VRAM)* | `13.57 tok/s` *(MTP)* / `17.02 tok/s` *(+ DFlash)* | `6,850 tok`: **`323.43 pp` (+13.7%) / `24.97 tg` (+28.6%)** *(84.0% acc, warm `28.17`)* | **`7,195 MiB`** | **100% needle, 10/10 code @ `15.85 tok/s`**. **`Q3_K_XXS + DFlash` hits `384–397 pp` (+35–40%)**. *Honest tradeoff: `UD-Q4_K_M + DFlash + ngram-cache` still holds short novel decode (`22.24` vs `17.02 tok/s`).* |
| **`Muse-Glimmer-1.5`** (`RCO-7460M-IQ2_XXS_RXS`, `6.95 GiB`) + **`DFlash2-Q2-600M`** | `-ngl 99 -ctk q8_0 -ctv q4_0 --spec-type draft-dflash2` *(negative test)* | `10.07 tok/s` *(-0.9% vs `10.16` solo)* | — | `8,057 MiB` | **Honest negative finding:** `Ninnix96`'s `DFlash2-Q2-600M` omits `tokenizer.ggml.*` (fails out-of-the-box in upstream `llama.cpp`). Even after splicing tokenizer metadata, 8 GB VRAM leaves zero room for DFlash's 260 MiB feature buffer (PCIe copies + 31.8% acc), so solo `-ngl 99` (`10.16 tok/s`) stays faster. |

*Deployed `llama-swap` 16K + `mmproj` headroom configs (verified `0 MiB` idle VRAM when unloaded):* `gemma-4-26b-a4b` (`cache 4600`), `inkling-2-mini` (`cache 5200`), and `qwen4-35b-a3b-gsq-rco` (`cache 4800`), keeping Q4 variants registered as `-q4` fallbacks.

---

## `Loyal-6GB` (26.9B Dense Ternary `TQ1_0` — 100% in 8 GB VRAM up to 32K!)

Using [`LoyalAI/loyal-6gb`](https://huggingface.co/LoyalAI/loyal-6gb) (`loyal-6gb.gguf`, **5.74 GiB**, SHA-256 `fd6c4ab8...c079` verified — rotated ternary `TQ1_0` + explicit-post Hadamard on `Qwen3.8-27B` hybrid Gated DeltaNet + full attention) built on `llama.cpp` `1f1e6cb` + `runtime/llama-cpp-explicit-post.patch` (`-DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_OPENMP=OFF`), the **entire 26.9B dense model fits 100% inside GTX 1070 8 GB VRAM even at 32K context** (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0`). Raw capture: [`results/loyal_6gb_gtx1070.json`](results/loyal_6gb_gtx1070.json).

| Context Arm | Load Time | Idle / Peak VRAM (of 8 GB) | Novel Mean (`pp` / `tg`) | Long-Ctx Needle (`pp` / `tg`) | Needle | Quality Checks |
|---|---:|---:|---:|---:|:---:|---|
| **8K** (`-c 8192`) | **2.87 s** | 6,163 / **6,513 MiB** | `22.16` / **`6.70 tok/s`** *(6.64–6.78)* | `6,910 tok`: **`70.55 pp` / `6.33 tg`** | **PASS** *(warm delta `4.20 s`)* | **2/2** OpenAI tool-calling PASS, **10/10** `merge_intervals` coding tests PASS |
| **16K** (`-c 16384`) | **3.01 s** | 6,455 / **6,805 MiB** | — | `14,684 tok`: **`65.42 pp` / `6.03 tg`** | **PASS** *(warm delta `4.46 s`)* | `106.6 W` mean GPU power (`84 °C` max) |
| **32K** (`-c 32768`) | **3.01 s** | 7,079 / **7,429 MiB** | Smoke: `19.65` / **`6.50 tok/s`** | — | — | **763 MiB free VRAM** at 32K context |

*Note:* Because `Loyal-6GB` runs 100% compute-bound on the GTX 1070 (zero DDR4 offloading), GPU power rises to `105–133 W` mean (`156 W` peak) vs. `33–44 W` on CPU-offloaded MoEs — trading raw token speed for **true 26.9B dense quality, 100% 8K/16K needle retrieval, 2/2 exact tool schemas, and 10/10 coding accuracy with zero system RAM dependency**.

---

## M4 Mac mini (24 GB) `Splash 1.9.1 + DFlash2` vs. `MoEShift 0.1.0-alpha.12` vs. 2016 GTX 1070

Re-tested on the **exact same 3 distinct never-repeated coding prompts** (`p1_intervals`, `p2_sql_dau`, `p3_asyncio_pool`, `temp=0`, `max_tokens=160`) + 4K needle-in-a-haystack check on the Apple M4 Mac mini (10c CPU / 10c GPU / 16c ANE, 24 GB Unified Memory, `17.76 GiB` recommended max working set, macOS `26.5.2`). Raw capture: [`results/m4_splash_moeshift_bench.json`](results/m4_splash_moeshift_bench.json).

| Machine & Engine | Model & Quant | Novel Mean `tg` | Novel `pp` / TTFT | 4K–5K Long-Ctx (`pp` / `tg`) | Needle | Draft Accept | Memory Footprint |
|---|---|---:|---:|---:|:---:|---:|---|
| **M4 · `MoEShift alpha.8`** *(prior ref)* | `Qwen4-35B-A3B` (`UD-Q4_K_M`, 33 GB) | `11.96 tok/s` | — | — | — | — | SSD streaming |
| **M4 · `MoEShift alpha.12`** *(default `t=8`)* | `Qwen4-35B-A3B` (`UD-Q4_K_M`, 33 GB) | `10.15 tok/s` *(9.67–10.68)* | `10.74` / `10.30 s` | `160.2` / `9.11 tok/s` | PASS | — | `6.12 GB` host RSS |
| **M4 · `MoEShift alpha.12`** *(tuned `t=10`)* | `Qwen4-35B-A3B` (`UD-Q4_K_M`, 33 GB) | `11.40 tok/s` *(11.01–11.69)* | `14.47` / `5.09 s` | `192.7` / `9.78 tok/s` | PASS | — | `6.12 GB` host RSS |
| **GTX 1070 · `Track 3D`** *(llama.cpp)* | `Qwen4-35B-A3B` (`UD-Q4_K_M`, 33 GB) | `22.24 tok/s` *(43.2 warm)* | — | `283.2` / `18.46 tok/s` | PASS | `dflash+ngram` | 7.7 GB VRAM + 48 GB DDR4 (`44 W`) |
| **M4 · `Splash 1.9.1 + DFlash2`** | `Qwen4-35B-A3B` (`UD-Q4_K_M`, 33 GB) | **`27.44 tok/s`** *(24.58–29.81)* | `29.52` / `2.02 s` | **`470.5` / `20.76 tok/s`** | **PASS** | **`53.1%` / `64.2%`** | `1.47 GB` RSS + `15.18 GB` Metal (`16.65 GB` total)* |
| **M4 · `Splash 1.9.1 + DFlash2`** | `Inkling-2-Mini` (`UD-IQ3_XXS`, 11.7 GB) | **`42.88 tok/s`** *(41.20–44.24)* | **`174.1` / `0.43 s`** | **`310.3` / `45.12 tok/s`** *(5,085 tok)* | **PASS** | **`55.0%` / `60.7%`** | `0.75 GB` RSS + `14.23 GB` Metal (`14.98 GB` total)* |
| **GTX 1070 · `Track 3D`** *(llama.cpp)* | `Inkling-2-Mini` (`UD-Q4_K_XL`, 16.4 GB) | `19.40 tok/s` | — | `21.83 tok/s` *(8K)* | PASS | `dspark` | 7.8 GB VRAM + 48 GB DDR4 (`34 W`) |

*\*`Splash 1.9.1` reports Metal private buffers separately from POSIX RSS; both `Qwen4` (`4,456/10,240` experts cached in Metal + PLE SSD streaming) and `Inkling-2-Mini` (`100%` RAM-resident) triggered macOS `memory_pressure: warning` on 24 GB while staying thermally `nominal`. Note: `Inkling-2-Mini` compares `UD-IQ3_XXS` (M4, 100% RAM) vs. `UD-Q4_K_XL` (GTX 1070).*

**Key Dec 2026 takeaway:** On the **exact same 33 GB `Qwen4-35B-A3B-UD-Q4_K_M`**, **`Splash 1.9.1 + DFlash2` delivers a `2.41×` speedup over tuned `MoEShift alpha.12`** (`11.40 → 27.44 tok/s` novel, `470.5 pp` / `20.76 tg` @ 4K) — **beating our Track 3D GTX 1070 by `+23.4%` on novel prompts** (`27.44` vs `22.24 tok/s`)! The 2016 GTX 1070 still wins on warm repeats (`43.2 tok/s`), `Gemma-4-26B` (`28.13 tok/s` novel, `328 pp` @ 8.7K), and **95B `NemoChonk`** (`16.40 tok/s`), and stays whisper-quiet at `34–44 W` with plenty of 48 GB RAM headroom. *(Compatibility note: Google AI Edge LiteRT's Apple Core AI NPU backend for Gemma 4 E2B strictly requires **macOS 27+** and cannot run natively on macOS `26.5.2`; `Splash 1.9.1` uses the private ANE framework on macOS `26.4+`.)*

---

## Bonus Tuning Findings (`--moe-cache-cpu-share`, Stacked Speculation, NemoChonk MTP)

We ran a strictly sequential 6-config sweep ([`benchmark_bonus_tuning.py`](benchmark_bonus_tuning.py) → [`results/bonus_tuning.json`](results/bonus_tuning.json)) to test three community-suggested knobs. Honest results — **we only deployed strict winners**:

| Test Config | Short Warm `tg` | Long-Context (`~8K` / `~6.2K`) | Peak VRAM | Verdict & Action |
|---|---:|---|---:|---|
| **`qwen4_cpu_share_095`** (`--moe-cache-cpu-share 0.95`) | 29.14 mean *(26.03 / 32.25)* | 8K: `pp 141.33` (-31%), `tg 5.00` (-38%) | 7,665 MiB | **Regressed** — hurt Qwen4 cache warmup & 8K badly. **Rejected.** |
| **`qwen4_dflash_ngram`** (`--spec-type draft-dflash,ngram-cache`) | **33.34 mean** *(33.15 / 33.53)* | 8K: `pp 224.18` (+9.5%), `tg 9.05` (+13%), delta `11.88` (+30%) | 7,667 MiB | **Strict Win** — +1.15 tok/s short, +13–30% 8K decode, `85.4%` accept, +2 MiB VRAM. **Deployed.** |
| **`inkling_cpu_share_095`** (`--moe-cache-cpu-share 0.95`) | **19.49 mean** *(18.93 / 20.05)* | 10K: `pp 141.25`, `tg 19.93`, delta `21.00` | 7,781 MiB | **Strict Win** — +8.6% to +11.7% over 17.95 tok/s, zero degradation at 10K! **Deployed.** |
| **`nemochonk_cpu_share_095`** (`--moe-cache-cpu-share 0.95`) | **14.91 mean** *(14.66 / 15.16)* | 6.2K: `pp 130.70`, `tg 13.53` (+2.1%), delta `14.23` | 7,347 MiB | **Modest Win** — both warm runs beat prior 14.50 tok/s, +14 MiB VRAM. **Deployed.** |
| **`nemochonk_mtp_cpumoe`** (`draft-mtp`, 2.5 GiB `mtp.gguf`) | — | — | — | **Blocked (upstream file error)** — see below. **Not deployed.** |
| **`nemochonk_mtp_cache`** (`--moe-cache-mib 800` + `draft-mtp`) | — | — | — | **Blocked (upstream file error)** + `llama.cpp` warned `800 MiB` is too small to cache even 1 MoE layer on 95B. **Not deployed.** |

> **Why NemoChonk MTP failed:** We downloaded `mudler/NemoChonk-Nano-95B-A7B-Abliterated-APEX-GGUF/mtp.gguf` and verified an exact bit-for-bit match against Hugging Face (`2,686,181,376` bytes, SHA-256 `5500a31c6f1baf0c987f111e415ec8c860d2946539640cd0ba0721bf6929cef8` matching HF's `x-linked-etag`). However, `llama.cpp b13597` immediately rejects the upstream file on load with:
> `llama_model_load: error loading model: tensor 'token_embd.weight' data is not within the file bounds, model is corrupted or incomplete`.

---

## The 5 Optimizations That Unlocked +36% to +121% Speedups

1. **`--no-mmproj-offload` on every multimodal model:**
   By default, `llama-server` puts `mmproj` (`0.6–3.2 GB`) on the GPU — eating up to 40% of an 8 GB card even during text decode. On `NemoChonk-Nano-95B-A7B`, keeping its `3.2 GB` `mmproj-F16.gguf` in 48 GB system RAM was the difference between an OOM crash and loading cleanly (`4,941 MiB`). On all other models, it freed `0.6–2.0 GB` of high-bandwidth GDDR5 VRAM for MoE experts and draft models.
2. **Dynamic GPU MoE Expert Cache (`--cpu-moe --moe-cache-mib N` + selective `--moe-cache-cpu-share 0.95`):**
   Baseline `--cpu-moe` left **3.2–4.7 GB of GTX 1070 VRAM completely idle**. Turning that unused VRAM into a dynamic GPU LRU cache for hot MoE experts outperformed static layer pinning on short-prompt `Qwen4-35B-A3B` (`32.19` vs `28.87 tok/s`) and boosted `NemoChonk-Nano-95B-A7B` by **+64%**. Adding `--moe-cache-cpu-share 0.95` pushed `Inkling-2-Mini` to **19.49–20.05 tok/s** and `NemoChonk-95B` to **14.91–15.16 tok/s**, though it *hurt* `Qwen4-35B-A3B` at 8K context — proving per-model tuning matters.
3. **Why `Inkling-2-Mini` More Than Doubled (`8.80 → 19.49–20.05 tok/s`) — Looped MoE Synergy:**
   Adding `draft-dspark` *alone* with CPU MoE actually **slowed** `Inkling-2-Mini` down (`8.80 → 6.71 tok/s`) because verifying speculative batches on DDR4-2133 was too expensive for a looped transformer (which executes its middle 12 layers 3× per token). Adding `--moe-cache-mib 3600 --moe-cache-cpu-share 0.95` kept the hot looped experts in 256 GB/s GDDR5 while offloading rare misses cleanly to the CPU, turning `draft-dspark` into a **2.21×–2.28× speedup** even at 10K context!
4. **Speculative Decoding (`draft-dflash,ngram-cache`, `draft-dspark`, `draft-mtp`):**
   - `Qwen4-35B-A3B` + `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (230 MB) + **`ngram-cache`**: **83.5–85.4% acceptance** → **33.34 tok/s** *(33.53 peak)*
   - `Gemma-4-26B-A4B-it` + `mtp-gemma-4-26B-A4B-it.gguf` (441 MB) + `-ncmoe 20`: **89.9% acceptance** → **30.77 tok/s** *(and **24.5–26.9 tok/s** at 14.7K!)*
   - `Inkling-2-Mini` + `dspark-Inkling-2-Mini-Q8_0.gguf` (481 MB) + `--moe-cache-mib 3600 --moe-cache-cpu-share 0.95`: **19.49–20.05 tok/s**
   - `Muse-Glimmer-1.5-30B` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.8 GB) + **`--fit-target 2400`**: reserving 2.4 GB of VRAM during `--fit on` prevented the dense model from filling all 8 GB before `dflash` loaded, unlocking **59.4% acceptance** and **+36.1%** speed (`2.33 → 3.17 tok/s`).
5. **100% Native Stack + Persistent Pascal PTX Cache:**
   Purging Docker/containerd left idle host RAM at ~780 MiB. Setting `CUDA_CACHE_PATH=/home/ubuntu/ai/nv_cache` (`CUDA_CACHE_MAXSIZE=2147483648`) eliminated the ~15 s per-swap Pascal `sm_61` PTX JIT recompile penalty, and `-np 1 -fa on -ctk q8_0 -ctv q8_0` avoided `llama-server`'s default 4-slot KV cache waste.

### What Did *Not* Work (Negative Findings & Pitfalls to Avoid)
- **`-lm none` + `--moe-cache-cpu-share 0.95` on a 4-core CPU is a catastrophic trap:** While `-lm none` unlocks in-graph MoE cache lookup & fill (`CUDA_Host`) and **more than doubled `Qwen4-35B-A3B`** (`6.46 → 13.54 tok/s` novel, `8.05 → 14.50 tok/s` 8K, `cpu-share=0`), combining `-lm none` with `--moe-cache-cpu-share 0.95` on a 4c/4t i5-6500 (`-t 4`) **collapsed `NemoChonk-95B` by -72%** (`14.02 → 3.88 tok/s`) and **halved `Inkling-2-Mini` 10K decode** (`20.63 → 10.35 tok/s`). Always keep `-lm auto` when `--moe-cache-cpu-share > 0` on 4-core hosts (`results/novel_prompt_winner.json`).
- **Warm-repeat vs. honest novel-prompt gap on dynamic MoE caches:** Repeating a single prompt lets `Qwen4-35B-A3B` hit **40.64 tok/s** (`41.82 peak`) on `build-winner`, whereas genuinely novel coding/SQL/asyncio prompts run at **13.54 tok/s** (and **14.50 tok/s** at 8K). Conversely, static-pinned **`Gemma-4-26B-A4B`** (`-ncmoe 20 -lm none`) shows almost zero drop (`30.77` warm → **`28.13 tok/s` novel**, **`327.9 tok/s` 8.7K prefill**), and `Inkling-2-Mini` (`18.44 tok/s` novel) and `NemoChonk-95B` (`14.02 tok/s` novel) stay rock-steady!
- **`--moe-cache-cpu-share 0.95` is NOT universally better:** While it boosted `Inkling-2-Mini` (**17.95 → 20.05 tok/s**, holding **20.63 tok/s** at 10K context) and `NemoChonk-95B` (**14.50 → 15.16 tok/s**), it **severely regressed `Qwen4-35B-A3B` at 8K context** (`pp` dropped **-31%** from `204.7 → 141.3 tok/s`, `tg` dropped **-38%** from `8.02 → 5.00 tok/s`, and delta TTFT regressed to `9.03 s`). Always benchmark per model (`results/bonus_tuning.json`).
- **Speculative decoding *without* a GPU MoE cache can slow looped MoEs down:** Adding `draft-dspark` to `Inkling-2-Mini` under plain `--cpu-moe` dropped speed from **8.80 → 6.71 tok/s**; only pairing it with `--moe-cache-mib 3600` turned it into a **2.28×** win.
- **Corrupted upstream `NemoChonk-95B` `mtp.gguf`:** `mudler/NemoChonk-Nano-95B-A7B-Abliterated-APEX-GGUF/mtp.gguf` (SHA-256 `5500a31c...`, verified exact match against Hugging Face ETag) fails to load in `llama.cpp b13597` with `tensor 'token_embd.weight' data is not within the file bounds, model is corrupted or incomplete`. Also note `--moe-cache-mib 800` is too small for even 1 MoE layer on 95B.
- **Dense `--fit on` + large draft model OOM trap:** On `Muse-Glimmer-1.5-30B`, `--fit on --fit-target 256` packs the base model up to 7.6 GB VRAM *before* loading the 1.8 GB `dflash` draft, causing an immediate `cudaMalloc` OOM. You must reserve headroom explicitly (`--fit-target 2400`).
- **The NVIDIA 580 / `CUDA 13.0` Pascal trap:** Driver `580.196.07` reports `CUDA Version: 13.0` in `nvidia-smi`, which tricks Pascal (`sm_61`) users into downloading CUDA 13.x builds (which dropped Pascal). Always use **CUDA 12.8** builds/toolkits on GTX 10-series cards.

---

## End-to-End NVIDIA NOCA Setup (Computer-Use & Browser-Use)

[NVIDIA NOCA (Open Computer Agent)](https://github.com/NVIDIA/NOCA) runs an isolated **OpenShell** agent sandbox on the Mac mini while routing all planning and vision/tool-calling requests over LAN to `ubuntu-gpu.local:8080` (`qwen4-35b-a3b`):

```
[Mac mini: NOCA OpenShell Sandbox (mac-agent)]
        │  http://host.openshell.internal:8090/v1
        ▼
[Mac mini: noca router (:8090)] ──► LAN ──► [ubuntu-gpu.local:8080 (llama-swap + GTX 1070)]
        │                                       └─ Qwen4-35B-A3B @ 33.3 tok/s (native vision + tool calls)
        ▼
[Mac mini Target Controllers]
  ├─ :8000 computer_controller (macOS Screen Recording + Accessibility)
  ├─ :8001 browser_controller  (Chrome / CDP)
  └─ :8002 terminal_controller (Shell execution)
```

Verified live with `noca-smoke-1`: `Qwen4-35B-A3B` on the GTX 1070 planned the task inside `mac-agent`, executed `uname -m && sw_vers -productVersion` via the Mac mini's `:8002` terminal controller, and passed NOCA's evidence-gated assessor (`status: succeeded`, `used_requests: 4`, verbatim output `arm64 / 26.5.2`).

### Live Hybrid NOCA E2E, OpenAI Tool-Calling & Multimodal Vision Verification (`build-winner`)

- **Live Hybrid M4 Eyes + GTX 1070 Brain E2E ([`results/hybrid_noca_e2e.json`](results/hybrid_noca_e2e.json)):** Sending a 1280×800 macOS UI screenshot through `noca router (:8090)` → [`apple-noca-parser`](https://github.com/kaswani29/apple-noca-parser) on the M4 ANE (**428–467 ms**, 0 MiB GPU VRAM, 19 elements detected) and routing the Set-of-Mark table to `gemma-4-26b-a4b` on the GTX 1070 selected `#16 ("Export CSV")` cleanly at pixel `[713.7, 566.0]` (dead-center inside `[600, 530, 830, 594]`, untouched `Delete Account`) in **4.90 s warm / 7.90 s uncached** — **4.0× faster than sending the raw PNG through multimodal vision (31.65 s)**.
- **OpenAI Tool-Calling & Strict JSON Schema ([`results/multimodal_tools_winner.json`](results/multimodal_tools_winner.json)): 8/8 PASS (100%)** across `gemma-4-26b-a4b` (28.4 tok/s), `inkling-2-mini` (20.1–28.0 tok/s), `nemochonk-nano-95b-a7b` (12.6–15.0 tok/s), and `qwen4-35b-a3b` (7.8–9.4 tok/s).
- **Multimodal PNG Vision (`--no-mmproj-offload`): 3/3 PASS (5/5 text & button accuracy each)** — `gemma-4-26b-a4b` **29.97 tok/s** (31.65 s), `inkling-2-mini` **22.91 tok/s** (32.20 s), `qwen4-35b-a3b` **6.95 tok/s** (67.11 s).
- **Abliterated `qwen4-35b-a3b-abliterated` tip:** Loads cleanly at `7,705 / 8,192 MiB` VRAM with `dflash` active (28.6% novel acceptance); pass `chat_template_kwargs: {"enable_thinking": false}` when you want concise outputs without spending the token budget inside `<think>`.

### Quick Setup on Apple Silicon macOS
```bash
# Installs NOCA v0.0.1 + cosign, starts OpenShell gateway & router -> ubuntu-gpu.local:8080,
# registers local mac-mini target, and links mac-agent sandbox:
./configs/noca-setup.sh

# Run a browser or terminal task powered by your GTX 1070:
noca task start mac-agent --task-id demo-1 --approve-tools \
  --query "Open the browser and check example.com"
```
*(For full macOS desktop GUI clicks on `:8000`, grant **Screen Recording** and **Accessibility** to `~/.noca/services/0.0.1/computer_controller` in System Settings → Privacy & Security, then run `noca vm services restart mac-mini`.)*

---

## r/LocalLLaMA FAQ

- **Wait — Pascal `sm_61` on CUDA 13.0? Doesn't CUDA 13 drop Pascal?**
  The **NVIDIA 580-server driver (`580.196.07`)** is the final branch supporting Pascal (`sm_61`) while reporting CUDA 13.0 driver compatibility. Running `llama.cpp b13597` compiled with CUDA 12.x/PTX support works cleanly on the GTX 1070; the main gotcha is Pascal's ~15 s PTX JIT compile on first launch, which we permanently eliminated by pinning `CUDA_CACHE_PATH=/home/ubuntu/ai/nv_cache` (`CUDA_CACHE_MAXSIZE=2147483648`).
- **How painful is loading 33–38 GB models off a spinning 2 TB HDD?**
  A true cold read from the Seagate HDD takes **105–234 s** depending on model size (35.7 GB NemoChonk is ~234 s, 32.8 GB Qwen4 is ~145 s). **However**, with 48 GB RAM, Linux keeps recently read GGUFs in the OS page cache — in our sweep, reloading `Qwen4-35B-A3B` from RAM page cache took just **7.73 seconds**! Set `ttl: 900` (or higher) in `llama-swap.yaml` and you rarely hit cold HDD latency.
- **Why is the GTX 1070 only pulling 33–44 W instead of 150 W?**
  Idle power with `nvidia-smi -pm 1` is **7.1 W**. During hybrid CPU-MoE + GPU inference, decode is bound by DDR4-2133 / PCIe expert transfers rather than FP32 shader saturation, so the GTX 1070 cruises at **33–44 W** and **60–67 °C** — whisper-quiet and cheap to leave running 24/7.
- **How does NVIDIA NOCA work without Docker on the GPU server?**
  All NOCA containers (OpenShell gateway + `mac-agent` sandbox) and target controllers run on the **Mac mini**, while `noca router` (`:8090`) simply proxies OpenAI-compatible `/v1/chat/completions` calls over Wi-Fi to `http://ubuntu-gpu.local:8080/v1`. The Ubuntu server stays 100% native (`llama-server` + `llama-swap`).
- **Which model should I pick for long context (8K–16K) on 8 GB VRAM?**
  - **Best all-rounder for 8K–16K:** **`Gemma-4-26B-A4B-it`** (`-ncmoe 20` + `draft-mtp`) holds **250–291 tok/s prefill** and **24.5–26.9 tok/s decode** at 14.7K tokens with ~80% MTP acceptance.
  - **Best 10K coding/reasoning MoE:** **`Inkling-2-Mini`** (`--moe-cache-mib 3600 --moe-cache-cpu-share 0.95` + `draft-dspark`) sustains **19.9–21.0 tok/s** at 10K tokens.
  - **Best short-turn / NOCA tool-calling:** **`Qwen4-35B-A3B`** (`draft-dflash,ngram-cache`) leads short-prompt decode at **33.3 tok/s** and still hits **210–224 tok/s prefill** with **2.6–3.9 s warm KV-cache follow-ups** at 8K–13K (though long-context decode drops to `9.1–11.9 tok/s` as dynamic LRU cache gets thrashed by prefill).

---

## Repository Structure

- [`docs/index.html`](docs/index.html) — [Interactive Benchmark Explorer](https://kaswani29.github.io/gtx1070-local-ai-noca/) for novel and repeated prompts, context, hardware, power, loading modes and raw runs. Open the file offline or refresh its embedded data with `python3 benchmark_data.py --write`.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Run `python3 validate_repo.py` with PyYAML installed, then `python3 benchmark_data.py` to verify the embedded measurements.
- [`configs/llama-swap.yaml`](configs/llama-swap.yaml) — Final deployed `llama-swap v285` config for all 6 model entries (auto-swap + 15-min idle unload)
- [`configs/llama-swap.service`](configs/llama-swap.service) — Systemd unit for boot-time native `llama-swap` on Ubuntu 24.04.5
- [`configs/noca-setup.sh`](configs/noca-setup.sh) — One-command NVIDIA NOCA (`v0.0.1`) setup script for Apple Silicon macOS → LAN `llama-swap`
- [`benchmark_ubuntu_gpu.py`](benchmark_ubuntu_gpu.py) — Reproducible text + vision + VRAM/RAM + speculative acceptance benchmark runner
- [`benchmark_long_context.py`](benchmark_long_context.py) — 4K / 8K / 14K needle-in-a-haystack, prefill/decode, warm KV-cache delta TTFT, and abliterated smoke test
- [`benchmark_bonus_tuning.py`](benchmark_bonus_tuning.py) — Sequential tuning sweep (`--moe-cache-cpu-share`, stacked `draft-dflash,ngram-cache`, NemoChonk MTP)
- [`benchmark_novel_winner.py`](benchmark_novel_winner.py) — Strictly sequential honest novel-prompt + `-lm auto` vs `-lm none` vs `-ncmoe 33` benchmark on `build-winner`
- [`build_autoinstall.py`](build_autoinstall.py) — Unattended Ubuntu 24.04.5 LTS Server Autoinstall USB generator (Wi-Fi + SSH key + mDNS)
- [`computer_use_test.py`](computer_use_test.py) — Lightweight read-only macOS screenshot + click-grounding test script
- [`configs/hybrid-routing/`](configs/hybrid-routing/) — OpenCode v2 + LiteLLM cloud/local fallback routing templates & 1-command `ubuntu_gpu_status.sh` dashboard
- [`AGENT_PLAYBOOK.md`](AGENT_PLAYBOOK.md) — Multi-agent orchestration log (what worked & didn't across Neon XHigh, Codex Astra High, Neon High, and Helium High)
- [`results/`](results/) — Raw JSON benchmark captures ([`baseline_qwen4_glimmer.json`](results/baseline_qwen4_glimmer.json), [`baseline_inkling_gemma4.json`](results/baseline_inkling_gemma4.json), [`baseline_nemochonk.json`](results/baseline_nemochonk.json), [`optimized_all5.json`](results/optimized_all5.json), [`long_context.json`](results/long_context.json), [`bonus_tuning.json`](results/bonus_tuning.json), [`track4_1_2_gpu_eval.json`](results/track4_1_2_gpu_eval.json), [`novel_prompt_winner.json`](results/novel_prompt_winner.json), [`multimodal_tools_winner.json`](results/multimodal_tools_winner.json), [`hybrid_noca_e2e.json`](results/hybrid_noca_e2e.json), [`track3_and_muse8gb_eval.json`](results/track3_and_muse8gb_eval.json), [`track3d_cache_fill_eval.json`](results/track3d_cache_fill_eval.json), [`loyal_6gb_gtx1070.json`](results/loyal_6gb_gtx1070.json), [`m4_splash_moeshift_bench.json`](results/m4_splash_moeshift_bench.json), [`gsq_rco_wave1_gtx1070.json`](results/gsq_rco_wave1_gtx1070.json), [`tandem_v073_wave2_gtx1070.json`](results/tandem_v073_wave2_gtx1070.json), [`polystrata_wave3_gtx1070.json`](results/polystrata_wave3_gtx1070.json), [`pascal_iq2_kernel_hillclimb_gtx1070.json`](results/pascal_iq2_kernel_hillclimb_gtx1070.json), [`m4_metal4_kernel_hillclimb.json`](results/m4_metal4_kernel_hillclimb.json), [`m4_omlx_089_bench.json`](results/m4_omlx_089_bench.json), [`pascal_pr_verifications_gtx1070.json`](results/pascal_pr_verifications_gtx1070.json))

---

## Quick Usage from Any LAN Client (OpenCode / OpenClaw / Cline / curl)

- **OpenAI Base URL:** `http://ubuntu-gpu.local:8080/v1`
- **API Key:** `local` (any non-empty string)
- **Web Swap Dashboard:** `http://ubuntu-gpu.local:8080/ui/`
- **Aliases:** `coding` / `qwen4` (`qwen4-35b-a3b`), `qwen4-abliterated`, `gemma4` (`gemma-4-26b-a4b`), `inkling` (`inkling-2-mini`), `nemochonk` (`nemochonk-nano-95b-a7b`), `glimmer` (`muse-glimmer-1.5-30b`)

```bash
# Re-run the full benchmark suite
python3 benchmark_ubuntu_gpu.py --label custom --out results/custom.json

# Run 4K / 8K / 14K long-context + needle benchmark
python3 benchmark_long_context.py --out results/long_context.json

# Test coding completion via curl
curl http://ubuntu-gpu.local:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"coding","messages":[{"role":"user","content":"Write a Python binary search"}]}'
```
