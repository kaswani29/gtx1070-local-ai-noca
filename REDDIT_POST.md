# Ready-to-Post Draft for `r/LocalLLaMA`

**Suggested Title:**
> **Revived a 2016 GTX 1070 (8 GB) + 48 GB DDR4-2133 PC: Honest Novel-Prompt Benchmarks on 5 Late-2026 MoEs (Gemma-4-26B @ 28.1 tok/s, Inkling-2-Mini @ 18.8 tok/s, NemoChonk-95B @ 14.1 tok/s, Qwen4-35B @ 285 pp / 14.5 tg @ 8K) + Two `llama.cpp` Pascal/MoE Patches (+69% Q8_0 FA / 4.01 TFLOPS) + NVIDIA NOCA**

---

**Post Body:**

I pulled a 2016 desktop out of storage (**Intel i5-6500 4c, 48 GB DDR4-2133, EVGA GTX 1070 8 GB Pascal `sm_61`, 2 TB spinning HDD**), wiped it with headless **Ubuntu 24.04.5 LTS Server** (`0 MiB` GUI VRAM, ~780 MiB idle RAM), installed **NVIDIA `580.196.07` + CUDA 12.8** + **100% native `llama.cpp` + `llama-swap v285`** (no Docker), and ran a disciplined **Baseline → Optimized → Custom C++/CUDA Patch → Honest Novel-Prompt** benchmark suite across **5 late-2026 multimodal models**.

Then I wired it over Wi-Fi to my **Apple M4 Mac mini** running **NVIDIA NOCA (`v0.0.1`)** (OpenShell sandbox + local computer/browser/terminal controllers), plus built a **486 KB native Swift 6 Apple Neural Engine `noca/parser`** (33–123 ms/frame) so the M4 acts as the *eyes* and the 2016 GTX 1070 acts as the *brain*.

### 1. Honest Novel-Prompt Benchmarks (3 Distinct Never-Repeated Prompts + 8K/10K Needle)

*(Quick confession upfront — because `r/LocalLLaMA` deserves honest data: on our first pass, repeating the same prompt 3× at `temp=0` inflated `Qwen4-35B-A3B` warm decode to **33–41 tok/s** by hitting the CRF-pinned subset of the 4 GB MoE cache + `ngram-cache` matching its own previous output! So we rebuilt our benchmark around **3 completely distinct coding prompts — never repeated** — plus 6K–10K needle-in-a-haystack prefill/decode.)*

All runs below are on our native **CUDA 12.8 `61-real` + `-march=native` Skylake AVX2** build (`build-winner`, including both patches below):

| Model (All Native Vision + Tool Use) | Deployed Flags | Novel Prompt Mean / Med | Long-Ctx Prefill (`pp`) | Long-Ctx Decode (`tg`) | Warm Delta TTFT | VRAM (of 8 GB) |
|---|---|---:|---:|---:|---:|---:|
| **`Gemma-4-26B-A4B-it`** *(26B MoE, 4B act)* | `-ncmoe 20 -lm none --spec-type draft-mtp` | **28.13 / 27.75 tok/s** | **327.9 tok/s** *(8.7K)* | **23.91 tok/s** | **1.77 s** | 7.87 GB |
| **`Inkling-2-Mini`** *(26.4B Looped MoE)* | `--moe-cache-mib 3600 --moe-cache-cpu-share 0.95 -lm auto --spec-type draft-dspark` | **18.44 / 18.82 tok/s** | 148.0 tok/s *(10K)* | **20.63 tok/s** | 3.50 s | 7.78 GB |
| **`NemoChonk-Nano-95B-A7B`** *(**95B MoE**, 6.7B act)* | `--moe-cache-mib 2400 --moe-cache-cpu-share 0.95 -lm auto` | **14.02 / 14.12 tok/s** | 134.3 tok/s *(5.7K)* | **13.44 tok/s** | 2.80 s | 7.35 GB |
| **`Qwen4-35B-A3B`** *(35B MoE, 3B act)* | `--moe-cache-mib 4000 -lm none --spec-type draft-dflash,ngram-cache` | **13.54 / 9.35 tok/s** *(23.2 peak novel; 41.8 warm repeat)* | **285.7 tok/s** *(8K)* | **14.50 tok/s** | **1.36 s** | 7.67 GB |
| **`Muse-Glimmer-1.5-30B`** *(30B Dense)* | `--no-mmproj-offload --fit-target 2400 --spec-type draft-dflash` | **3.17 tok/s** | 24.0 tok/s | 3.17 tok/s | 3.18 s | 7.85 GB |

*All models pass 100% needle retrieval, native PNG vision checks, and run at only **33–44 W GPU power** (7–10 W idle).*

---

### 2. Two Real `llama.cpp` Patches We Wrote & Verified on GTX 1070 Silicon

1. **Track 1 — Loop-Weighted MoE Cache (`src/llama-moe-cache.cpp`, 5 files, +138/-47, zero CUDA kernel ABI changes):**
   - **Bug found in `master` (post-`#33130`):** On looped MoEs like `Inkling-2-Mini` (middle 12 layers execute 3× per token), per-layer `clock[pil]` ticks 3× faster than 1× outer layers, so `ClassLRU` decays CRF 3× faster and **evicts 3×-hot looped experts 3× faster** than single-pass layers!
   - **Fix:** Per-`visits` frequency-class threshold tables (`LLAMA_MOE_CACHE_LOOP_PRIORITY=1`, zero kernel changes).
   - **GTX 1070 CUDA0 results:** `test-moe-cache-ops` **26/26 PASS** (0 warnings), **+1.77 pp** GPU hit rate, **-577 MiB** PCIe upload, **+5.8% short / +6.2% 8K decode** (`20.29 → 21.55 tok/s`) on `Inkling-2-Mini`, and **0% regression (+0.2%)** on non-looped `Qwen4`.

2. **Track 2 — Pascal `sm_61` Grouped `Q8_0` FlashAttention DP4A (`ggml/src/ggml-cuda/fattn-tile.cuh`, 2 files, +108/-11):**
   - Targets grouped `Q8_0/Q8_0` `flash_attn_tile` across `D = 128 / 256 / 512` — **including `D=128, ncols=8..16`** speculative verification tiles that open draft `#34201` skips! Cuts `D=256` static shared mem `45.6 KB → 23.7 KB` and `D=512` K-barriers `15 → 1`.
   - **GTX 1070 CUDA0 results:** `test-backend-ops -o FLASH_ATTN_EXT` **4,743/4,743 PASS** (0 warnings); microbench **1.47×–1.69× (+47% to +69%, up to 4.01 TFLOPS!)**; end-to-end **Gemma-4 8K prefill +5.1% (and +20.5% combined with `-lm none`: `271.6 → 327.9 tok/s`)**.

---

### 3. Biggest Pitfalls & Negative Findings (Save Yourself Hours!)

- **CRITICAL `-lm none` + `--moe-cache-cpu-share 0.95` interaction on 4-core CPUs:**
  - On `Qwen4` (`--moe-cache-cpu-share 0`), adding `-lm none` unlocked CUDA in-graph MoE cache (`19.5 GiB CUDA_Host` pinned) and gave **+110% novel decode (`6.46 → 13.54`)**, **+98% 8K prefill (`144.4 → 285.7`)**, and **+80% 8K decode (`8.05 → 14.50`)**!
  - **HOWEVER**, combining `-lm none` with `--moe-cache-cpu-share 0.95` on a 4-core CPU (`-t 4`) **crushed `NemoChonk-95B` by -72%** (`14.02 → 3.88 tok/s`) and **halved `Inkling-2-Mini` 10K decode** (`20.63 → 10.35 tok/s`)! **Rule:** Use `-lm none` with `--moe-cache-cpu-share 0`, keep `-lm auto` with `--moe-cache-cpu-share 0.95`.
- **Open PR `#27721` (CUDA Graphs on `sm_61`):** 100% stable (0 crashes), **but regressed dynamic MoE-cached `Qwen4` by -9.7% short / -38.9% 8K decode** on GTX 1070 — excluded from our build (sharing full data on `#27721`).
- **`--no-mmproj-offload` is mandatory on 8 GB VRAM:** Keeping `0.6–3.2 GB` vision projectors in system RAM is what allowed `NemoChonk-95B` (`3.2 GB` mmproj) to load in 19 s instead of OOMing.
- **Looped-MoE speculative trap:** Adding `draft-dspark` *without* a GPU MoE cache slowed `Inkling-2-Mini` from `8.80 → 6.71 tok/s`; pairing it with `--moe-cache-mib 3600 --moe-cache-cpu-share 0.95` turned it into **18.8–20.6 tok/s (2.3×)**.
- **NVIDIA 580 / CUDA 13.0 trap:** Driver `580.196.07` reports `CUDA Version: 13.0` in `nvidia-smi`, tricking Pascal users into downloading broken CUDA 13.5 builds — always use **CUDA 12.8** (`-DCMAKE_CUDA_ARCHITECTURES=61`) on Pascal.

---

### 4. Open-Source Repos & Upstream `llama.cpp` PRs (All Public, Apache-2.0, Raw JSONs & Charts Included)
- **Upstream `llama.cpp` PR `#35646` (Track 1 — Loop-Weighted MoE Cache):** https://github.com/ggml-org/llama.cpp/pull/35646
- **Staged Track 2 Branch (`sm_61` Grouped `Q8_0` DP4A FlashAttention, +69% / 4.01 TFLOPS — queued next per 1-open-PR rule):** https://github.com/kaswani29/llama.cpp/tree/cuda-pascal-sm61-fattn-tile-dp4a
- **GTX 1070 Benchmark Data on PR `#27721`:** https://github.com/ggml-org/llama.cpp/pull/27721#issuecomment-7979378141
- **Full Benchmarks, 4 Charts, `llama-swap.yaml`, NOCA Setup & Raw JSONs:** https://github.com/kaswani29/gtx1070-local-ai-noca
- **Auto-Tuner CLI for 8–16 GB GPUs (`llama-swap.yaml` exporter + CUDA 12.8 `sm_61` build script):** https://github.com/kaswani29/pascal-moe-tuner
- **486 KB Native Swift 6 Apple M4 ANE Drop-In `noca/parser` (33–123 ms/frame):** https://github.com/kaswani29/apple-noca-parser

Happy to test any other flags or models that fit in 48 GB RAM + 8 GB VRAM!
