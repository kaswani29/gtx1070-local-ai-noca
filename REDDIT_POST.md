# Draft Post for `r/LocalLLaMA`

**Suggested Title:**
> **Revived a 2016 GTX 1070 (8 GB) + 48 GB DDR4-2133 PC: Running Qwen4-35B-A3B at 32.2 tok/s (2.7× my M4 Mac mini), Gemma-4-26B-A4B at 30.8 tok/s, Inkling-2-Mini at 18 tok/s, and NemoChonk-95B at 14.5 tok/s — powering NVIDIA NOCA over LAN**

---

**Post Body:**

I had an old 2016 desktop sitting in a closet for 5 years (**Intel i5-6500, 48 GB DDR4-2133, EVGA GTX 1070 8 GB Pascal `sm_61`, 2 TB spinning HDD**). Instead of letting it collect dust, I wiped it with a fresh headless **Ubuntu 24.04.5 LTS Server** (`0 MiB` GUI VRAM, ~780 MiB idle RAM), installed **NVIDIA 580-server + 100% native `llama.cpp b13597` + `llama-swap v285`** (no Docker), and benchmarked **5 late-2026 multimodal models** "as is" vs. systematically optimized.

Then I wired it over Wi-Fi to my **Apple M4 Mac mini** running **NVIDIA NOCA (`v0.0.1`)** (OpenShell sandbox + local computer/browser/terminal controllers) so the 2016 GPU PC acts as the local AI brain for coding and desktop/browser automation.

### Before vs. After Optimization Benchmarks (All Native Vision + Tool Use)

Every test was run from the Mac mini over LAN (`http://ubuntu-gpu.local:8080/v1`, temp `0.0`, median of 3 warm runs + synthetic UI PNG vision test):

| Model | Arch / Size | Baseline (`--cpu-moe`) | Optimized | Gain | Warm TTFT | Vision PNG | Speculative Acc. | VRAM (of 8 GB) | GPU Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-Q4_K_M`) | 35B MoE (3B act) · 32.8 GB | 20.36 tok/s | **32.19 tok/s** | **+58%** | 0.23s | 16.5s | 71.5% (`dflash`) | 7.67 GB | 44 W |
| **Gemma-4-26B-A4B-it** | 26B MoE (4B act) · 15.6 GB | 17.96 tok/s | **30.77 tok/s** | **+71%** | 0.34s | **28.7 tok/s** (8s) | 89.9% (`mtp`) | 7.87 GB | 37 W |
| **Inkling-2-Mini** | 26.4B Looped MoE · 16.4 GB | 8.80 tok/s | **17.95 tok/s** *(18.8 peak)* | **+104% (2.04×)** | 0.61s | 15.6 tok/s (7.6s) | 80.6% (`dspark`) | 7.75 GB | 33 W |
| **NemoChonk-Nano-95B-A7B** | **95B MoE** (6.7B act) · 35.7 GB | 8.84 tok/s | **14.50 tok/s** | **+64%** | 0.38s | 14.3 tok/s (12.5s) | — (`moe-cache`) | 7.33 GB | 34 W |
| **Muse-Glimmer-1.5-30B** | 30B Dense · 14.6 GB | 2.33 tok/s | **3.17 tok/s** | **+36%** | 3.18s | 3.1 tok/s | 59.4% (`dflash`) | 7.85 GB | 33 W |

For context: on my **24 GB Apple M4 Mac mini** (using MoEShift SSD streaming), `Qwen4-35B-A3B` gets **11.96 tok/s**. Having **48 GB of cheap DDR4-2133 RAM** + an 8 GB Pascal GPU beats the M4 Mac mini by **2.69×** because zero weights stream from disk!

### 5 Things I Learned Optimizing Pascal `sm_61` + 48 GB RAM

1. **`--no-mmproj-offload` is mandatory on 8 GB VRAM:** Keeping the vision projector (`0.6–3.2 GB`) in system RAM freed 20–40% of the GTX 1070 for hot MoE experts and draft models. On `NemoChonk-95B`, the 3.2 GB `mmproj-F16.gguf` caused an instant OOM without it — with `--no-mmproj-offload`, a **95B model** loaded in 19 s and hit **14.50 tok/s**.
2. **Dynamic GPU MoE LRU Cache (`--moe-cache-mib`) > static `-ncmoe` on large MoEs:** Baseline `--cpu-moe` left 3.2–4.7 GB of GDDR5 sitting completely idle. Turning that into a dynamic GPU expert cache beat static `-ncmoe 33` on Qwen4 (`32.19` vs `28.87 tok/s`) and gave NemoChonk-95B a **+64%** boost with zero draft model.
3. **Wild finding on `Inkling-2-Mini` (Looped MoE):** Adding `draft-dspark` *without* a GPU MoE cache actually **hurt** speed (`8.80 → 6.71 tok/s`) because verifying speculative batches across 3× looped middle layers on DDR4-2133 was too slow. Adding `--moe-cache-mib 3600–3800` put the hot looped experts in 256 GB/s GDDR5, turning `draft-dspark` (80.6% acceptance) into a **2.04×–2.13× jump (`17.95–18.77 tok/s`)**.
4. **Reserving VRAM for dense `dflash` (`--fit-target 2400`):** On `Muse-Glimmer-1.5-30B`, `--fit on` packed the base model to 7.6 GB and crashed loading the 1.8 GB `dflash` draft. Setting `--fit-target 2400` reserved room for `dflash` and lifted it +36% (`2.33 → 3.17 tok/s`).
5. **NVIDIA NOCA works great with local `llama-swap`:** Pointing `noca router` (`--type local --base-url http://ubuntu-gpu.local:8080`) at `qwen4-35b-a3b` worked out of the box — `Qwen4-35B-A3B` planned inside the OpenShell sandbox, ran tools on the Mac mini target, and passed NOCA's evidence-gated assessor on the first try.

**Full reproducible configs, systemd units, NOCA setup script, benchmark script, and raw JSON logs:**
https://github.com/kaswani29/gtx1070-local-ai-noca

Happy to answer questions or test other flags/models that fit in 48 GB RAM + 8 GB VRAM!
