# Reviving a 2016 GTX 1070 (8 GB) + 48 GB RAM PC into a 33 tok/s Headless Local AI & NVIDIA NOCA Server

Turn an old **2016 Pascal GPU (EVGA GTX 1070, 8 GB GDDR5)** + **48 GB DDR4-2133 RAM** desktop into a **100% native, headless Ubuntu 24.04.5 LTS** inference server running **late-2026 frontier MoE models (26B–95B)** over LAN — driving **coding agents** and **NVIDIA NOCA** (Open Computer Agent) desktop/browser automation from an **Apple M4 Mac mini**.

> **Headline result:** After systematic optimization (`--no-mmproj-offload`, GPU MoE expert LRU caching via `--moe-cache-mib`, `--moe-cache-cpu-share 0.95`, static layer pinning `-ncmoe`, and speculative decoding with **stacked `draft-dflash,ngram-cache` / `draft-dspark` / `draft-mtp`**), a 10-year-old 8 GB GTX 1070 runs **`Qwen4-35B-A3B` at 33.34 tok/s** *(33.53 peak — **2.79× faster than a 24 GB Apple M4 Mac mini's 11.96 tok/s**)*, **`Gemma-4-26B-A4B-it` at 30.77 tok/s** *(and **24.5–26.9 tok/s** all the way out to **14.7K context**)*, **`Inkling-2-Mini` at 19.49 tok/s** *(20.05 peak — **2.28× speedup**)*, and a **95-billion-parameter multimodal MoE (`NemoChonk-Nano-95B-A7B`) at 14.91 tok/s** *(15.16 peak)* — all at **33–44 W GPU power**.

---

---

## Visual Progression Charts

### Baseline vs. Optimized Across All 5 Models (vs. Apple M4 Mac mini)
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
| **Inference Stack** | **100% Native** `/opt/llama-cpp/llama-server` (`llama.cpp b13597`, Docker purged!) + **`llama-swap v285`** (`http://ubuntu-gpu.local:8080/v1`) | **NVIDIA NOCA `v0.0.1`** + **OpenShell `v0.1.4`** (`noca router` `:8090` → `ubuntu-gpu.local:8080`) |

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
- **Apple M4 Mac mini (24 GB, MoEShift SSD streaming):** `Qwen4-35B-A3B` runs at **11.96 tok/s**.
- **2016 GTX 1070 + 48 GB DDR4-2133 PC (`ubuntu-gpu`):** `Qwen4-35B-A3B` runs at **20.36 tok/s baseline → 32.19 tok/s (DFlash) → 33.34 tok/s (DFlash + ngram-cache)** (**2.79× faster than the M4 Mac mini!**) because all 33 GB of MoE experts stay resident in 48 GB RAM while hot experts + attention + KV cache + DFlash run in the GTX 1070's 256 GB/s GDDR5 VRAM.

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
- **`--moe-cache-cpu-share 0.95` is NOT universally better:** While it boosted `Inkling-2-Mini` (**17.95 → 20.05 tok/s**, holding **19.93 tok/s** at 10K context) and `NemoChonk-95B` (**14.50 → 15.16 tok/s**), it **severely regressed `Qwen4-35B-A3B` at 8K context** (`pp` dropped **-31%** from `204.7 → 141.3 tok/s`, `tg` dropped **-38%** from `8.02 → 5.00 tok/s`, and delta TTFT regressed to `9.03 s`). Always benchmark per model (`results/bonus_tuning.json`).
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

- [`configs/llama-swap.yaml`](configs/llama-swap.yaml) — Final deployed `llama-swap v285` config for all 6 model entries (auto-swap + 15-min idle unload)
- [`configs/llama-swap.service`](configs/llama-swap.service) — Systemd unit for boot-time native `llama-swap` on Ubuntu 24.04.5
- [`configs/noca-setup.sh`](configs/noca-setup.sh) — One-command NVIDIA NOCA (`v0.0.1`) setup script for Apple Silicon macOS → LAN `llama-swap`
- [`benchmark_ubuntu_gpu.py`](benchmark_ubuntu_gpu.py) — Reproducible text + vision + VRAM/RAM + speculative acceptance benchmark runner
- [`benchmark_long_context.py`](benchmark_long_context.py) — 4K / 8K / 14K needle-in-a-haystack, prefill/decode, warm KV-cache delta TTFT, and abliterated smoke test
- [`benchmark_bonus_tuning.py`](benchmark_bonus_tuning.py) — Sequential tuning sweep (`--moe-cache-cpu-share`, stacked `draft-dflash,ngram-cache`, NemoChonk MTP)
- [`build_autoinstall.py`](build_autoinstall.py) — Unattended Ubuntu 24.04.5 LTS Server Autoinstall USB generator (Wi-Fi + SSH key + mDNS)
- [`computer_use_test.py`](computer_use_test.py) — Lightweight read-only macOS screenshot + click-grounding test script
- [`configs/hybrid-routing/`](configs/hybrid-routing/) — OpenCode v2 + LiteLLM cloud/local fallback routing templates & 1-command `ubuntu_gpu_status.sh` dashboard
- [`AGENT_PLAYBOOK.md`](AGENT_PLAYBOOK.md) — Multi-agent orchestration log (what worked & didn't across Neon XHigh, Codex Astra High, Neon High, and Helium High)
- [`results/`](results/) — Raw JSON benchmark captures ([`baseline_qwen4_glimmer.json`](results/baseline_qwen4_glimmer.json), [`baseline_inkling_gemma4.json`](results/baseline_inkling_gemma4.json), [`baseline_nemochonk.json`](results/baseline_nemochonk.json), [`optimized_all5.json`](results/optimized_all5.json), [`long_context.json`](results/long_context.json), [`bonus_tuning.json`](results/bonus_tuning.json))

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
