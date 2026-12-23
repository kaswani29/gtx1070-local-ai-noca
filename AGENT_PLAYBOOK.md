# Multi-Agent Playbook: How We Built & Tuned a 33 tok/s GTX 1070 AI Server

This is an honest, field-tested write-up of the **multi-agent architecture** we used to turn a 2016 EVGA GTX 1070 (8 GB) + 48 GB DDR4-2133 desktop into a headless 26B–95B MoE inference server (`ubuntu-gpu`), benchmark it rigorously, build companion tooling, and prepare upstream patches — all orchestrated from an Apple M4 Mac mini.

If you want to replicate this workflow with multiple coding/research agents without burning GPU time, duplicating upstream PRs, or introducing benchmark noise, start here.

---

## 1. The Orchestrator Pattern & Single-GPU-Lock Rule

Hardware tuning is **half parallel software work, half strictly serialized physical measurement**. Treating both the same way ruins results.

```text
                    ┌────────────────────────────────────────┐
                    │       Parent Orchestrator Agent        │
                    │  (holds lock policy, reviews outputs,  │
                    │   keeps git commits human-reviewed)    │
                    └───────────────────┬────────────────────┘
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        │                               │                               │
        ▼                               ▼                               ▼
┌────────────────────┐        ┌────────────────────┐        ┌────────────────────┐
│  STRICT SERIAL     │        │   PARALLEL LAN     │        │   PARALLEL LAN     │
│  SINGLE-GPU LOCK   │        │   (Mac mini only)  │        │   (Mac mini only)  │
│                    │        │                    │        │                    │
│  1 agent at a time │        │  • Research scout  │        │  • Systems coding  │
│  touches ubuntu-gpu│        │  • Charting / SVG  │        │  • Config templates│
│  (benchmarks,      │        │  • Repo docs & PR  │        │  • Playbooks &     │
│   llama-swap       │        │    prior-art checks│        │    unit-tested     │
│   reloads, tuning) │        │                    │        │    Python/C++/CUDA │
└────────────────────┘        └────────────────────┘        └────────────────────┘
```

### The Non-Negotiable Rules
1. **Exactly one agent holds the `ubuntu-gpu` lock at a time.** Never let two agents SSH to `ubuntu-gpu`, curl `:8080`, or restart `llama-swap` concurrently. Even a tiny background health probe can skew warm KV-cache timings, evict the MoE LRU cache, or trigger a 145–234 s HDD model swap mid-sweep.
2. **Parallelize everything on the Mac mini.** While the GPU agent waits through multi-minute HDD cold loads and 4K–14K needle sweeps, 2–4 sibling agents can scout upstream PRs, write unit-tested tooling, generate charts, and draft routing configs with zero contention.
3. **Stage deliverables in scratch first.** Non-lock agents write ready-to-review artifacts to an isolated scratch directory instead of running `git commit` / `git push` behind the orchestrator's back.
4. **Honest negative results over cherry-picking.** Every experiment gets logged raw in `results/*.json`, and regressions (e.g., `--moe-cache-cpu-share 0.95` hurting `Qwen4-35B-A3B` at 8K context, or the corrupted upstream `NemoChonk` `mtp.gguf`) stay documented right next to the wins.

---

## 2. Model Roles: What Each Model Excelled At (and Where It Hit Limits)

We matched agent roles deliberately rather than asking one model to do everything.

| Agent / Model | Role | What It Excelled At | Observed Limitations / Caveats |
|---|---|---|---|
| **Gemini Neon (XHigh)** | Prior-art & upstream PR scout | Deep live-web / GitHub scouting before coding started. Caught real upstream `llama.cpp` `master` bugs (**`#33130`** and **`#35301`**) and stopped us from duplicating an already-open PR (**`#34201`**). | Higher latency/cost — best reserved for high-leverage research gates before committing engineering hours, not routine edits. |
| **Codex (`gpt-6.3-astra` High)** | Deep self-contained systems coding | Exceptional rigor on isolated C++/CUDA/Python systems work: built **`pascal-moe-tuner`** (**34/34 tests passing**), wrote a zero-ABI **Track 1 MoE cache patch**, authored a **Track 2 `sm_61` DP4A CUDA kernel + 33K-logit ASan simulation**, and ran deep security audits. | **Network-isolated sandbox.** It cannot search GitHub/issues or fetch upstream PR status on its own — you **must** pair it with an online research scout first and pass exact findings in its prompt. |
| **Codex (`gpt-6.2-sol` High)** | Scoped CI, packaging & install scripts | Fast, zero-rework delivery on bounded repo engineering: shipped GitHub Actions CI for **`pascal-moe-tuner`** (**27.5 s**, 12.4K tokens, 22 s green run across Python 3.10–3.13) and **`apple-noca-parser`** (**270.5 s**, 88.4K tokens, `macos-15` Swift CI + 211-line hardened `install_launchagent.sh`, green first try). | Same network-isolated sandbox as `gpt-6.3-astra`. Reserve `gpt-6.3-astra` High for deep C++/CUDA kernels and threat modeling; reach for `gpt-6.2-sol` High for CI matrices, packaging, and scoped refactors. |
| **Gemini Neon (High)** | Stateful benchmark execution & data viz | Reliable end-to-end orchestration of long, stateful hardware sweeps (`ubuntu-gpu` model reloads, 4K–14K needle runs, VRAM/power capture, JSON logging) plus crisp SVG/PNG chart engineering (`chart1`–`chart3`). | Needs explicit lock boundaries in its brief so sibling tasks don't collide during long sweeps; always verify exact numbers against raw `results/*.json` before publishing. |
| **Gemini Helium (High)** | Fast parallel utility & docs delivery | Quick turnaround on practical developer tooling: read-only environment inspection, schema-verified OpenCode v2 / LiteLLM routing configs, macOS-compatible Bash dashboards (`bash 3.2`-safe), and concise community docs. | Best scoped to well-bounded deliverables (configs, scripts, docs) rather than multi-hour kernel/architecture debugging. |

---

## 3. Concrete Failure Modes This Setup Avoided

1. **Duplicate upstream work (`#34201`):** Sending the online scout (`Gemini Neon XHigh`) *before* launching the coding agent prevented us from burning hours re-implementing work already open upstream, and surfaced real `master` regressions (`#33130`, `#35301`) that shaped our Track 1 / Track 2 scope.
2. **Sandbox blind spots:** Because Codex (`gpt-6.3-astra` High) runs network-isolated, handing it a vague "go optimize `llama.cpp`" prompt would have risked reinventing existing patches. Feeding it the scout's exact PR/issue digest turned it into a laser-focused systems engineer.
3. **Corrupted benchmark runs:** Enforcing the single-GPU lock meant every `tok/s`, TTFT, VRAM, and wattage number in `results/*.json` reflects one clean model on a quiet 48 GB host (`~780 MiB` idle RAM) — never tainted by concurrent SSH probes or background swaps.
4. **Silent "vibe-coded" regressions:** Running full sequential checks caught that `--moe-cache-cpu-share 0.95` was a **+8.6% to +11.7%** win on `Inkling-2-Mini` and a modest win on `NemoChonk-95B`, yet **regressed `Qwen4-35B-A3B` by -31% prefill / -38% decode at 8K context**. We only deployed strict per-model winners.
5. **Broken upstream artifacts mistaken for config bugs:** Checking exact byte size and SHA-256 against Hugging Face's `x-linked-etag` proved `NemoChonk-95B`'s `mtp.gguf` was downloaded intact — the `tensor 'token_embd.weight' data is not within the file bounds` error was an upstream file issue, not a bad download.

---

## 4. Replicating This Playbook (5-Step Checklist)

1. **Scout first (online, high-reasoning model):** Check open PRs, known bugs, driver traps (e.g., NVIDIA 580 reporting CUDA 13.0 on Pascal `sm_61`), and exact CLI flags before writing a line of code.
2. **Lock the hardware node:** Assign **one** agent exclusive SSH + HTTP access to your GPU server; explicitly forbid all sibling agents from probing it (`DO NOT touch ubuntu-gpu`).
3. **Fan out software work in parallel:** While benchmarks run, dispatch isolated coding agents (with scout context pasted in!), charting agents, and config/doc agents writing to scratch directories.
4. **Verify before deploying:** Require raw JSON logs for every claim, syntax/unit tests for every script and tool (`bash -n`, `pytest`, ASan where applicable), and explicit schema checks for external configs (e.g., OpenCode v2 `providers` vs v1 `provider`).
5. **Human-gated git integration:** Review scratch outputs, verify numbers match `results/*.json`, then commit and publish once the lock holder finishes.
