# Reddit & X Post Drafts

Short, casual drafts ready to copy-paste. Full benchmarks, charts, raw JSONs, and configs live in the linked GitHub repos.

---

## Post #1 — `r/LocalLLaMA` (`gtx1070-local-ai-noca`)

**Attachment:** `assets/chart4_novel_prompt_honest.png` (from `kaswani29/gtx1070-local-ai-noca`)

**Title:**
> Pulled a 2016 GTX 1070 (8 GB) + 48 GB DDR4 PC out of storage to run late-2026 MoEs (honest novel-prompt benchmarks + 2 llama.cpp patches)

**Body:**

Had an old i5-6500 desktop with a GTX 1070 (8 GB), 48 GB DDR4-2133, and a spinning 2 TB HDD sitting in storage. Wiped it with headless Ubuntu 24.04.5 Server, put NVIDIA 580.196.07 + CUDA 12.8 on it (skip CUDA 13.x on Pascal — `nvidia-smi` reports 13.0 and it's a trap), and wired it up with native `llama.cpp` + `llama-swap v285` to my M4 Mac mini running NVIDIA NOCA.

One honest confession before the numbers: on my first pass I repeated the same prompt 3x at temp 0, which made `Qwen4-35B-A3B` look like 40.6 tok/s mean (41.8 peak) because it kept hitting the pinned subset of its 4 GB MoE cache + `ngram-cache`. So I re-ran everything with 3 completely different, never-repeated coding prompts plus 6K–10K needle-in-a-haystack checks:

- Gemma-4-26B-A4B-it (`-ncmoe 20 -lm none` + MTP): 28.1 tok/s novel, 327.9 pp / 23.9 tg at 8.7K
- Inkling-2-Mini (looped MoE, `-lm auto` + dspark): 18.4 tok/s novel, 20.6 tg at 10K
- NemoChonk-Nano-95B-A7B (`-lm auto`, 2.4 GB cache): 14.0 tok/s novel, 13.4 tg at 5.7K
- Qwen4-35B-A3B (`-lm none` + dflash,ngram-cache): 13.5 tok/s novel (23.2 peak novel; 41.8 warm repeat), 285.7 pp / 14.5 tg at 8K
- Muse-Glimmer-1.5-30B (dense): 3.2 tok/s

Everything passes needle retrieval, handles PNG vision, and sits around 33–44 W under load (~6–10 W idle).

A couple gotchas that cost me hours:
- `--no-mmproj-offload` is mandatory on 8 GB VRAM. Keeping the 0.6–3.2 GB vision projectors in RAM is the only reason NemoChonk-95B loads instead of OOMing.
- Combining `-lm none` with `--moe-cache-cpu-share 0.95` on a 4-core CPU crushed NemoChonk by -72% (14.0 → 3.9 tok/s) and halved Inkling 10K. Use `-lm none` with `cpu-share 0` (doubled Qwen4 novel decode), keep `-lm auto` with `cpu-share 0.95`.
- Open PR `#27721` (CUDA graphs on `sm_61`) ran stable for me, but regressed dynamic MoE-cached Qwen4 by -39% at 8K, so I left it out and shared the numbers on the PR.

I also ended up writing two small `llama.cpp` patches from this:
- PR `#35646` (loop-weighted MoE cache priority so looped MoEs like Inkling don't evict 3x-hot experts 3x faster): +6.2% 8K decode on Inkling, 0% regression on Qwen4 — https://github.com/ggml-org/llama.cpp/pull/35646
- Staged `sm_61` grouped Q8_0 DP4A FlashAttention branch (queued next): +47–69% in microbench (up to 4.01 TFLOPS, 4,743/4,743 PASS) — https://github.com/kaswani29/llama.cpp/tree/cuda-pascal-sm61-fattn-tile-dp4a

Full charts, raw JSONs, `llama-swap.yaml`, and NOCA setup: https://github.com/kaswani29/gtx1070-local-ai-noca
(Plus a tiny auto-tuner CLI for 8–16 GB cards if you want to skip the manual sweeps: https://github.com/kaswani29/pascal-moe-tuner)

PR `#27721` data comment: https://github.com/ggml-org/llama.cpp/pull/27721#issuecomment-7979378141

### X Draft #1

**Attachment:** `assets/chart4_novel_prompt_honest.png`

> Pulled a 2016 GTX 1070 (8 GB) + 48 GB DDR4 PC out of storage for local MoEs.
>
> Re-ran with strictly never-repeated prompts (warm repeats inflated Qwen4 to 41.8 tok/s):
> Gemma-4-26B: 28.1 tok/s
> Inkling-2-Mini: 18.4 (20.6 @ 10K)
> NemoChonk-95B: 14.0
> Qwen4-35B: 13.5 (285 pp @ 8K)
>
> 33–44 W load. Wrote two llama.cpp patches along the way (PR #35646 + sm_61 Q8_0 FA branch up to 4.01 TFLOPS).
>
> Full numbers, negative findings & configs: https://github.com/kaswani29/gtx1070-local-ai-noca

---

## Post #2 — `r/LocalLLaMA` (`apple-noca-parser`)

**Attachment:** `assets/noca_ane_demo.gif` (from `kaswani29/apple-noca-parser` — https://raw.githubusercontent.com/kaswani29/apple-noca-parser/main/assets/noca_ane_demo.gif)

**Title:**
> Replaced the GPU screen parser in NVIDIA NOCA with a 486 KB Swift 6 Apple Neural Engine binary (33–123 ms/frame, 0 VRAM)

**Body:**

Running a GUI agent alongside a local LLM on an 8 GB card gets cramped fast if your screen parser eats 4–6 GB of VRAM.

Since I already had an M4 Mac mini sitting next to the GTX 1070, I wrote a small drop-in `noca/parser` provider in pure Swift 6 using Apple's Vision framework on the ANE. No SwiftPM dependencies, no model downloads, 486 KB release binary.

It takes a PNG/JPEG over loopback HTTP, fuses OCR + detected UI controls, and returns normalized click bounds plus an optional numbered Set-of-Mark image. On an M4 Mac mini it runs at 33 ms (fast OCR) to 123 ms (accurate OCR) per frame — e.g. 22/22 controls in 118 ms on a 1280×800 macOS Settings screenshot — while keeping 100% of the discrete GPU VRAM free for the LLM.

If you're on macOS 26 with Apple Intelligence enabled, there's also an optional `--enable-fm-guard` flag that uses `FoundationModels` to flag risky clicks (like Purchase or Delete Workspace) before the agent touches them.

Code and setup instructions: https://github.com/kaswani29/apple-noca-parser

### X Draft #2

**Attachment:** `assets/noca_ane_demo.gif` (from `kaswani29/apple-noca-parser`)

> Built a 486 KB native Swift 6 drop-in `noca/parser` for NVIDIA NOCA using Apple's Vision ANE.
>
> 33–123 ms/frame, 0 GPU VRAM, no deps or model downloads — plus an optional macOS 26 FoundationModels guard that flags Purchase/Delete buttons before an agent clicks.
>
> M4 Mac mini as the eyes, 2016 GTX 1070 as the brain: https://github.com/kaswani29/apple-noca-parser

---

## Post #3 — `r/homeassistant` / `r/wyzecam` (`local-front-door-ai`)

**Attachment:** `assets/demo_walkthrough.gif` (from `kaswani29/local-front-door-ai` — https://raw.githubusercontent.com/kaswani29/local-front-door-ai/main/assets/demo_walkthrough.gif)

**Title:**
> Built a free local alternative to Wyze Friendly Faces + smart door auto-unlock in Python + SQLite (works with Wyze, Frigate, HA & HomeKit)

**Body:**

I originally built this for my own Wyze front-door camera + smart door lock so I wouldn't need a $99/yr cloud plan just for face recognition and reliable arrival unlocks — then cleaned it up and open-sourced it so it works with Wyze (`docker-wyze-bridge`), Frigate, or any RTSP camera plus Home Assistant and HomeKit smart locks.

The core is pure Python + SQLite with zero core dependencies (`local-front-door-ai`). A few design choices I tried to keep strict:

- Device IDs are keyed locally with HMAC-SHA256 (no raw MACs stored) and saved in `0600` SQLite WAL files.
- Face learning is diversity-gated (`max_sim < 0.82` + protected anchor slots), so near-duplicates don't collapse the gallery while genuinely new angles get saved.
- Asymmetric presence tracking: a live reply can speed up a return, but a silent LAN never forces a departure — real lock automation requires an authoritative primary absence source (router or Home Assistant).
- Human-in-the-loop review: approving a suggestion links evidence for a new visitor only. It never silently attaches a phone or face to an existing resident, and it grants zero lock access.
- Fail-closed actuation: empty allowlist, visual unlock off, dry-run by default, and zero physical unlock commands in the CLI.

You can run the full 5-step walkthrough in under a minute with synthetic vectors (`python3 examples/demo_synthetic.py`) — no camera, HA instance, or model download needed.

Repo: https://github.com/kaswani29/local-front-door-ai

### X Draft #3

**Attachment:** `assets/demo_walkthrough.gif` (from `kaswani29/local-front-door-ai`)

> Open-sourced `local-front-door-ai`: a free, 100% local alternative to Wyze Friendly Faces + smart door lock arrival automation (works with Wyze, Frigate, Home Assistant & HomeKit).
>
> Pure Python + SQLite core, diversity-gated self-learning face gallery, Wi-Fi/BLE presence fusion, human review, and fail-closed dry-run by default.
>
> Try the 1-minute demo without a camera: https://github.com/kaswani29/local-front-door-ai
>
> Runs a synthetic demo in <1 min: https://github.com/kaswani29/local-identity-loop
