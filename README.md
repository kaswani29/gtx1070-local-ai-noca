# Reviving a 2016 GTX 1070 (8 GB) + 48 GB RAM PC into a 32 tok/s Headless Local AI & NVIDIA NOCA Server

Turn an old **2016 Pascal GPU (EVGA GTX 1070, 8 GB GDDR5)** + **48 GB DDR4-2133 RAM** desktop into a **100% native, headless Ubuntu 24.04.5 LTS** inference server running **late-2026 frontier MoE models (26B–95B)** over LAN — driving **coding agents** and **NVIDIA NOCA** (Open Computer Agent) desktop/browser automation from an **Apple M4 Mac mini**.

> **Headline result:** After systematic optimization (`--no-mmproj-offload`, GPU MoE expert LRU caching via `--moe-cache-mib`, static layer pinning `-ncmoe`, and speculative decoding with **DFlash / DSpark / MTP**), a 10-year-old 8 GB GTX 1070 runs **`Qwen4-35B-A3B` at 32.19 tok/s** (**2.69× faster than a 24 GB Apple M4 Mac mini's 11.96 tok/s**), **`Gemma-4-26B-A4B-it` at 30.77 tok/s**, **`Inkling-2-Mini` at 17.95 tok/s (2.04× speedup)**, and a **95-billion-parameter multimodal MoE (`NemoChonk-Nano-95B-A7B`) at 14.50 tok/s** — all at **33–44 W GPU power**.

---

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

All benchmarks were measured end-to-end from the Mac mini over Wi-Fi against `http://ubuntu-gpu.local:8080/v1` using [`benchmark_ubuntu_gpu.py`](benchmark_ubuntu_gpu.py) (temperature `0.0`, median of 3 warm runs + native vision PNG round-trip). Raw JSON logs are included in [`results/`](results/).

| Model (All Native Vision + Tool Use) | Architecture / Size | Baseline ("as is") | Optimized (Final) | Speedup | Warm TTFT | Vision PNG Run | Draft Accept Rate | Peak VRAM (of 8 GB) | GPU Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`** (`UD-Q4_K_M`) | 35B MoE (3B active) · 32.8 GB | 20.36 tok/s | **32.19 tok/s** | **+58.1%** | **0.234 s** | 16.5 s *(4.1s TTFT)* | **71.5%** (`draft-dflash`) | 7,665 MiB | 44.2 W |
| **`Gemma-4-26B-A4B-it`** *(heretic)* | 26B MoE (4B active) · 15.6 GB | 17.96 tok/s | **30.77 tok/s** | **+71.3%** | **0.341 s** | **28.68 tok/s** *(8.0 s)* | **89.9%** (`draft-mtp`) | 7,867 MiB | 36.8 W |
| **`Inkling-2-Mini`** *(abliterated)* | 26.4B Looped MoE (5.4B eff.) · 16.4 GB | 8.80 tok/s | **17.95 tok/s** *(18.77 peak)* | **+104.0% (2.04×)** | **0.608 s** | **15.63 tok/s** *(7.6 s)* | **80.6%** (`draft-dspark`) | ~7,750 MiB | 33.0 W |
| **`NemoChonk-Nano-95B-A7B`** *(ablit.)* | **95B MoE** (6.7B active) · 35.7 GB | 8.84 tok/s | **14.50 tok/s** | **+64.0%** | **0.381 s** | **14.27 tok/s** *(12.5 s)* | — (`--moe-cache-mib 2400`) | 7,333 MiB | 33.8 W |
| **`Muse-Glimmer-1.5-30B`** | 30B Dense · 14.6 GB | 2.33 tok/s | **3.17 tok/s** | **+36.1%** | 3.177 s | 3.06 tok/s *(37.4 s)* | **59.4%** (`draft-dflash`) | 7,849 MiB | 33.3 W |

### Comparison vs. Base Apple M4 Mac mini (24 GB Unified Memory)
- **Apple M4 Mac mini (24 GB, MoEShift SSD streaming):** `Qwen4-35B-A3B` runs at **11.96 tok/s**.
- **2016 GTX 1070 + 48 GB DDR4-2133 PC (`ubuntu-gpu`):** `Qwen4-35B-A3B` runs at **20.36 tok/s baseline → 32.19 tok/s optimized** (**2.69× faster than the M4 Mac mini!**) because all 33 GB of MoE experts stay resident in 48 GB RAM while hot experts + attention + KV cache + DFlash run in the GTX 1070's 256 GB/s GDDR5 VRAM.

---

## The 5 Optimizations That Unlocked +36% to +104% Speedups

1. **`--no-mmproj-offload` on every multimodal model:**
   By default, `llama-server` puts `mmproj` (`0.6–3.2 GB`) on the GPU — eating up to 40% of an 8 GB card even during text decode. On `NemoChonk-Nano-95B-A7B`, keeping its `3.2 GB` `mmproj-F16.gguf` in 48 GB system RAM was the difference between an OOM crash and loading cleanly in 19 s (`4,941 MiB`). On all other models, it freed `0.6–2.0 GB` of high-bandwidth GDDR5 VRAM for MoE experts and draft models.
2. **Dynamic GPU MoE Expert Cache (`--cpu-moe --moe-cache-mib N`):**
   Baseline `--cpu-moe` left **3.2–4.7 GB of GTX 1070 VRAM completely idle**. Turning that unused VRAM into a dynamic GPU LRU cache for hot MoE experts massively outperformed static layer pinning on `Qwen4-35B-A3B` (`32.19` vs `28.87 tok/s`), boosted `NemoChonk-Nano-95B-A7B` by **+64%** (`8.84 → 14.50 tok/s`), and was the key to unlocking `Inkling-2-Mini`.
3. **Why `Inkling-2-Mini` Doubled (`8.80 → 17.95–18.77 tok/s`) — Looped MoE Synergy:**
   Adding `draft-dspark` *alone* with CPU MoE actually **slowed** `Inkling-2-Mini` down (`8.80 → 6.71 tok/s`) because verifying speculative batches on DDR4-2133 was too expensive for a looped transformer (which executes its middle 12 layers 3× per token). Adding `--moe-cache-mib 3600–3800` kept the hot looped experts in 256 GB/s GDDR5 VRAM, turning `draft-dspark` (80.6% acceptance) into a **2.04×–2.13× speedup**!
4. **Speculative Decoding (`draft-dflash`, `draft-dspark`, `draft-mtp`):**
   - `Qwen4-35B-A3B` + `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (230 MB): **71.5% acceptance** → **32.19 tok/s**
   - `Gemma-4-26B-A4B-it` + `mtp-gemma-4-26B-A4B-it.gguf` (441 MB) + `-ncmoe 20`: **89.9% acceptance** → **30.77 tok/s**
   - `Inkling-2-Mini` + `dspark-Inkling-2-Mini-Q8_0.gguf` (481 MB) + `--moe-cache-mib 3600`: **80.6% acceptance** → **17.95 tok/s**
   - `Muse-Glimmer-1.5-30B` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.8 GB) + **`--fit-target 2400`**: reserving 2.4 GB of VRAM during `--fit on` prevented the dense model from filling all 8 GB before `dflash` loaded, unlocking **59.4% acceptance** and **+36.1%** speed (`2.33 → 3.17 tok/s`).
5. **100% Native Stack + Persistent Pascal PTX Cache:**
   Purging Docker/containerd left idle host RAM at ~780 MiB. Setting `CUDA_CACHE_PATH=/home/ubuntu/ai/nv_cache` (`CUDA_CACHE_MAXSIZE=2147483648`) eliminated the ~15 s per-swap Pascal `sm_61` PTX JIT recompile penalty, and `-np 1 -fa on -ctk q8_0 -ctv q8_0` avoided `llama-server`'s default 4-slot KV cache waste.

---

## End-to-End NVIDIA NOCA Setup (Computer-Use & Browser-Use)

[NVIDIA NOCA (Open Computer Agent)](https://github.com/NVIDIA/NOCA) runs an isolated **OpenShell** agent sandbox on the Mac mini while routing all planning and vision/tool-calling requests over LAN to `ubuntu-gpu.local:8080` (`qwen4-35b-a3b`):

```
[Mac mini: NOCA OpenShell Sandbox (mac-agent)]
        │  http://host.openshell.internal:8090/v1
        ▼
[Mac mini: noca router (:8090)] ──► LAN ──► [ubuntu-gpu.local:8080 (llama-swap + GTX 1070)]
        │                                       └─ Qwen4-35B-A3B @ 32.19 tok/s (native vision + tool calls)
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

## Repository Structure

- [`configs/llama-swap.yaml`](configs/llama-swap.yaml) — Final optimized `llama-swap v285` config for all 6 model entries (auto-swap + 15-min idle unload)
- [`configs/llama-swap.service`](configs/llama-swap.service) — Systemd unit for boot-time native `llama-swap` on Ubuntu 24.04.5
- [`configs/noca-setup.sh`](configs/noca-setup.sh) — One-command NVIDIA NOCA (`v0.0.1`) setup script for Apple Silicon macOS → LAN `llama-swap`
- [`benchmark_ubuntu_gpu.py`](benchmark_ubuntu_gpu.py) — Reproducible text + vision + VRAM/RAM + speculative acceptance benchmark runner
- [`build_autoinstall.py`](build_autoinstall.py) — Unattended Ubuntu 24.04.5 LTS Server Autoinstall USB generator (Wi-Fi + SSH key + mDNS)
- [`computer_use_test.py`](computer_use_test.py) — Lightweight read-only macOS screenshot + click-grounding test script
- [`results/`](results/) — Raw JSON benchmark captures ([`baseline_qwen4_glimmer.json`](results/baseline_qwen4_glimmer.json), [`baseline_inkling_gemma4.json`](results/baseline_inkling_gemma4.json), [`baseline_nemochonk.json`](results/baseline_nemochonk.json), [`optimized_all5.json`](results/optimized_all5.json))

---

## Quick Usage from Any LAN Client (OpenCode / OpenClaw / Cline / curl)

- **OpenAI Base URL:** `http://ubuntu-gpu.local:8080/v1`
- **API Key:** `local` (any non-empty string)
- **Web Swap Dashboard:** `http://ubuntu-gpu.local:8080/ui/`
- **Aliases:** `coding` / `qwen4` (`qwen4-35b-a3b`), `qwen4-abliterated`, `gemma4` (`gemma-4-26b-a4b`), `inkling` (`inkling-2-mini`), `nemochonk` (`nemochonk-nano-95b-a7b`), `glimmer` (`muse-glimmer-1.5-30b`)

```bash
# Re-run the full benchmark suite
python3 benchmark_ubuntu_gpu.py --label custom --out results/custom.json

# Test coding completion via curl
curl http://ubuntu-gpu.local:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"coding","messages":[{"role":"user","content":"Write a Python binary search"}]}'
```
