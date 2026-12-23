# Draft Post for `r/LocalLLaMA`

**Suggested Title:**
> **Revived a 2016 GTX 1070 (8 GB) + 48 GB DDR4-2133 PC: Qwen4-35B-A3B at 33.3 tok/s (2.8× my M4 Mac mini), Gemma-4-26B-A4B at 30.8 tok/s (24.5 tok/s @ 14.7K ctx!), Inkling-2-Mini at 20 tok/s, and NemoChonk-95B at 15 tok/s — powering NVIDIA NOCA over LAN**

---

**Post Body:**

I had an old 2016 desktop sitting in a closet for 5 years (**Intel i5-6500, 48 GB DDR4-2133, EVGA GTX 1070 8 GB Pascal `sm_61`, 2 TB spinning HDD**). Instead of letting it collect dust, I wiped it with a fresh headless **Ubuntu 24.04.5 LTS Server** (`0 MiB` GUI VRAM, ~780 MiB idle RAM), installed **NVIDIA 580-server + 100% native `llama.cpp b13597` + `llama-swap v285`** (no Docker), and benchmarked **5 late-2026 multimodal models** "as is" vs. systematically optimized — including **4K–14.7K long-context needle tests** and a **bonus tuning sweep** (`--moe-cache-cpu-share`, stacked speculative decoding, and NemoChonk MTP).

Then I wired it over Wi-Fi to my **Apple M4 Mac mini** running **NVIDIA NOCA (`v0.0.1`)** (OpenShell sandbox + local computer/browser/terminal controllers) so the 2016 GPU PC acts as the local AI brain for coding and desktop/browser automation.

### 1. Before vs. After Short-Prompt Benchmarks (All Native Vision + Tool Use)

Measured from the Mac mini over LAN (`http://ubuntu-gpu.local:8080/v1`, temp `0.0`, synthetic UI PNG vision test):

| Model | Arch / Size | Baseline (`--cpu-moe`) | Optimized (Final) | Gain | Warm TTFT | Vision PNG | Speculative / Cache | VRAM (of 8 GB) | GPU Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-Q4_K_M`) | 35B MoE (3B act) · 32.8 GB | 20.36 tok/s | **33.34 tok/s** *(33.53 peak)* | **+64%** | 0.23s | 16.5s | 83.5–85.4% (`dflash,ngram-cache`) | 7.67 GB | 44 W |
| **Gemma-4-26B-A4B-it** | 26B MoE (4B act) · 15.6 GB | 17.96 tok/s | **30.77 tok/s** | **+71%** | 0.34s | **28.7 tok/s** (8s) | 89.9% (`mtp` + `-ncmoe 20`) | 7.87 GB | 37 W |
| **Inkling-2-Mini** | 26.4B Looped MoE · 16.4 GB | 8.80 tok/s | **19.49 tok/s** *(20.05 peak)* | **+121% (2.21×)** | 0.61s | 15.6 tok/s (7.6s) | `dspark` + `cpu-share 0.95` | 7.78 GB | 34 W |
| **NemoChonk-Nano-95B-A7B** | **95B MoE** (6.7B act) · 35.7 GB | 8.84 tok/s | **14.91 tok/s** *(15.16 peak)* | **+69%** | 0.38s | 14.3 tok/s (12.5s) | `moe-cache 2400` + `cpu-share 0.95` | 7.35 GB | 34–44 W |
| **Muse-Glimmer-1.5-30B** | 30B Dense · 14.6 GB | 2.33 tok/s | **3.17 tok/s** | **+36%** | 3.18s | 3.1 tok/s | 59.4% (`dflash` + `--fit-target 2400`) | 7.85 GB | 33 W |

*(Also verified **`qwen4-35b-a3b-abliterated`** sharing the base `mmproj` + `dflash` draft: **29.52 tok/s** warm text @ 0.25s TTFT / 61.7% acceptance, **7.57 tok/s** vision PNG correctly spotting the red center rectangle.)*

For context: on my **24 GB Apple M4 Mac mini** (MoEShift SSD streaming), `Qwen4-35B-A3B` gets **11.96 tok/s**. Having **48 GB of cheap DDR4-2133 RAM** + an 8 GB Pascal GPU beats the M4 Mac mini by **2.79×** because zero weights stream from disk!

### 2. Long-Context Benchmarks (4K / 8K / 14.7K Needle-in-a-Haystack + Warm KV Reuse)

Everyone asks how hybrid CPU-MoE + 8 GB VRAM holds up past short prompts, so I benchmarked synthetic Python codebases at 4K, 8K, and 13.3K–14.7K tokens (`temp 0.0`, needle in the middle + second turn checking warm KV-cache delta TTFT):

| Model | Prompt Tokens | Prefill (`pp`) | Decode (`tg`) | Needle | Warm Delta TTFT (`cache_n`) | Delta `tg` |
|---|---:|---:|---:|:---:|---:|---:|
| **Qwen4-35B-A3B** (`dflash`) | 4,032 / 7,964 / 13,302 | 97 / 205 / **210 tok/s** | 6.4 / 8.0 / 7.8 tok/s | **3/3 PASS** | **2.6 / 6.6 / 3.3 s** | 7.6 / 9.2 / 8.8 tok/s |
| **Qwen4-35B-A3B** (`dflash,ngram-cache`) | 7,966 | **224.2 tok/s** | **9.05 tok/s** | **PASS** | **3.90 s** (`7,962`) | **11.88 tok/s** |
| **Gemma-4-26B-A4B** (`-ncmoe 20` + `mtp`) | 4,429 / 8,767 / 14,656 | **291 / 272 / 250 tok/s** | **26.9 / 26.4 / 24.5 tok/s** | **3/3 PASS** | **6.9 / 2.1 / 2.9 s** | 23.2 / 22.5 / **23.9 tok/s** |
| **Inkling-2-Mini** (`dspark` + `cpu-share 0.95`) | 10,077 | 141.3 tok/s | **19.93 tok/s** | **PASS** | **5.74 s** (`10,073`) | **21.00 tok/s** |
| **NemoChonk-95B** (`moe-cache 2400`) | 3,809 / 6,194 | 130 / **134 tok/s** | **13.2 / 13.3 tok/s** | **2/2 PASS** | **1.95 / 1.70 s** | **14.3 / 14.4 tok/s** |

**Huge surprise:** **`Gemma-4-26B-A4B` (`-ncmoe 20` + `draft-mtp`) absolutely crushed long context on 8 GB VRAM** — holding **250 tok/s prefill** and **24.5 tok/s decode** at **14,656 tokens** (`78–81%` MTP acceptance), over **3× faster** than `Qwen4-35B-A3B`'s `7.8 tok/s` at 13.3K! Static layer pinning doesn't get thrashed by long-context prefill, whereas Qwen4's dynamic GPU LRU cache gets evicted during prefill and DFlash acceptance drops from 72% to ~33%. **`Inkling-2-Mini`** also shocked me by holding **19.9–21.0 tok/s at 10K tokens**!

### 3. Bonus Tuning Sweep: What Helped vs. What Didn't (Honest Results)

- **Stacked `--spec-type draft-dflash,ngram-cache` on Qwen4: BIG WIN.** Lifted short decode from `32.19 → 33.34 tok/s` (`33.53` peak, `85.4%` accept), bumped 8K prefill `204.7 → 224.2 tok/s`, bumped 8K decode `8.02 → 9.05 tok/s` (`11.88 tok/s` on warm multi-turn delta), and cut 8K delta TTFT `6.63s → 3.90s` for only +2 MiB VRAM. **Kept!**
- **`--moe-cache-cpu-share 0.95` is model-dependent!**
  - On **`Inkling-2-Mini`**: **BIG WIN** — jumped `17.95 → 19.49 tok/s` mean (**20.05 peak**, **2.28×** over baseline!) and held **19.93–21.00 tok/s at 10K**. **Kept!**
  - On **`NemoChonk-95B`**: **Modest win** — nudged `14.50 → 14.91 tok/s` mean (**15.16 peak**) and 6.2K decode `13.25 → 13.53 tok/s`. **Kept!**
  - On **`Qwen4-35B-A3B`**: **REGRESSION** — slowed warmup (`26.0 / 32.3 tok/s`) and tanked 8K context (`pp 204.7 → 141.3 tok/s`, `tg 8.02 → 5.00 tok/s`). **Dropped!**
- **`NemoChonk-95B` + `draft-mtp` (`mudler/.../mtp.gguf`, 2.5 GiB): Blocked by upstream file bug.** Verified an exact bit-for-bit download against Hugging Face (`2,686,181,376` bytes, SHA-256 `5500a31c...` matching HF `x-linked-etag`), but `llama.cpp b13597` rejects it immediately (`tensor 'token_embd.weight' data is not within the file bounds, model is corrupted or incomplete`). Also confirmed `--moe-cache-mib 800` is too small for even 1 layer of a 95B MoE (`MoE cache budget is too small for 1 layers`).

### 4. Quick FAQ (Anticipating Questions)

- **Pascal `sm_61` on CUDA 13.0?** NVIDIA's proprietary **`580.196.07` (`580-server`)** driver is the final Pascal-supported branch (reporting CUDA 13.0 compatibility) and pairs cleanly with `llama.cpp b13597`. Pinning `CUDA_CACHE_PATH=/home/ubuntu/ai/nv_cache` kills the ~15s Pascal PTX JIT recompile on every model swap.
- **Spinning HDD load times vs. RAM-cached swaps?** Cold load from the 2 TB HDD is `105–234 s` for 16–36 GB models, **but** with 48 GB RAM Linux page-caches the GGUFs — reloading `Qwen4-35B-A3B` from RAM cache took only **7.73 seconds**!
- **Power draw?** `7.1 W` idle (`nvidia-smi -pm 1`), **33–44 W** during active inference (60–67 °C) because hybrid CPU-MoE decode is memory-bandwidth bound rather than shader bound.
- **How does NVIDIA NOCA work without Docker on the Ubuntu box?** OpenShell + NOCA target controllers run on the Mac mini, and `noca router` (`:8090`) forwards OpenAI-compatible requests over LAN to `http://ubuntu-gpu.local:8080/v1`. Passed NOCA's evidence-gated smoke test on the first try.
- **Key 8 GB VRAM tricks?** Always pass `--no-mmproj-offload` (saved 0.6–3.2 GB VRAM — prevented instant OOM on NemoChonk-95B), use `--moe-cache-mib` to fill idle VRAM (and `--fit-target 2400` on dense `Muse-Glimmer-30B` so `dflash` has room to load), and use `-np 1 -fa on -ctk q8_0 -ctv q8_0`.

**Full reproducible configs, systemd units, NOCA setup script, benchmark scripts, and all raw JSON logs:**
https://github.com/kaswani29/gtx1070-local-ai-noca

Happy to answer questions or test other flags/models that fit in 48 GB RAM + 8 GB VRAM!
