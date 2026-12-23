# Hybrid Multi-Provider Routing (Cloud Frontier + GTX 1070 Local AI)

Use frontier cloud models for **~95%** of hard architecture, deep debugging, and huge-context work — and seamlessly route lightweight chores, offline coding, privacy-sensitive prompts, and **429 / timeout / refusal failovers** to your **33 tok/s headless GTX 1070 + 48 GB RAM** server (`http://ubuntu-gpu.local:8080/v1`).

## Files in This Directory

| File | Purpose |
|---|---|
| [`opencode.json.example`](opencode.json.example) | Ready-to-copy **OpenCode v2** config wiring all 6 `ubuntu-gpu` models + optional `litellm-hybrid` failover provider |
| [`litellm_config.yaml`](litellm_config.yaml) | Ready-to-run **LiteLLM Proxy** config (`primary` cloud → auto-failover to `local-qwen4`, plus direct `local-*` aliases) |
| [`ubuntu_gpu_status.sh`](ubuntu_gpu_status.sh) | 1-command Mac mini terminal dashboard (`llama-swap`, active model, VRAM/temp/wattage, RAM/page cache, `noca router`) |

## Quick Model Selection Guide (GTX 1070 8 GB)

| Alias / ID | Short Decode | Long Context | Context | Best For |
|---|---:|---:|---:|---|
| `qwen4-35b-a3b` (`local-qwen4`) | **33.3 tok/s** | 9.1–11.9 tok/s (8K) | 16K | Default `small_model`, failover, tool calling, NOCA |
| `qwen4-35b-a3b-abliterated` (`local-abliterated`) | **29.5 tok/s** | — | 16K | Uncensored fallback with same vision + DFlash stack |
| `gemma-4-26b-a4b` (`local-gemma4`) | **30.8 tok/s** | **24.5–26.9 tok/s (14.7K)** | 16K | Long-context coding / reading repos locally |
| `inkling-2-mini` (`local-inkling`) | **19.5–20.0 tok/s** | **19.9–21.0 tok/s (10K)** | 16K | Looped MoE reasoning & 10K coding tasks |
| `nemochonk-nano-95b-a7b` (`local-nemochonk`) | **14.9 tok/s** | 13.2–14.4 tok/s (6.2K) | 8K | Heavy 95B multimodal MoE (abliterated) |
| `muse-glimmer-1.5-30b` (`local-glimmer`) | **3.2 tok/s** | — | 8K | 30B dense multimodal comparison |

> **Timeout tip:** Cold loads from the 2 TB Seagate HDD take **105–234 s**, while warm reloads from the 48 GB RAM OS page cache take **~7.7 s**. Both `llama-swap.yaml` and `litellm_config.yaml` use `360 s` timeouts and `ttl: 900` so you rarely hit cold reads.

---

## 1. OpenCode Setup (Already Installed: `opencode v2.5.1`)

Copy the example config into your global config (or per-project `opencode.json`) — **do not overwrite** an existing config without diffing first:

```bash
# Option A: Project-local config
cp opencode.json.example /path/to/your/project/opencode.json

# Option B: Global config (inspect ~/.config/opencode first)
ls -la ~/.config/opencode
cp opencode.json.example ~/.config/opencode/opencode.json
```

How it works:
- `model` stays on your frontier cloud model (`anthropic/claude-sonnet-4-6` — swap to any provider/model you have authenticated).
- `small_model` routes lightweight background tasks (titles, summaries, small edits) to `ubuntu-gpu/qwen4-35b-a3b` at **33 tok/s** for **$0**.
- Switch models interactively anytime inside OpenCode to any `ubuntu-gpu/*` entry, or switch to `litellm-hybrid/primary` for automatic failover.
- *(Note: OpenCode v2 uses `providers` / `package` / `settings` / `capabilities`. If you are on OpenCode v1, rename those keys to `provider` / `npm` / `options` / `modalities`.)*

---

## 2. Automatic Failover with LiteLLM Proxy

`litellm` is not installed on this Mac mini yet. Install it cleanly with `uv` or `pipx`:

```bash
# Install
uv tool install 'litellm[proxy]'
# (or: pipx install 'litellm[proxy]')

# Start local failover router on :4000
export ANTHROPIC_API_KEY="sk-ant-..."
export LITELLM_MASTER_KEY="sk-local-hybrid-dev"
litellm --config litellm_config.yaml --host 127.0.0.1 --port 4000
```

Failover behavior:
- Requests to `primary` hit `anthropic/claude-sonnet-4-6`.
- On **429 rate limits, 5xx errors, timeouts, or connection drops** → LiteLLM automatically retries on `local-qwen4` (`ubuntu-gpu/qwen4-35b-a3b`).
- On **content-policy refusals** → `content_policy_fallbacks` routes to `local-qwen4` (change to `["local-abliterated"]` in `litellm_config.yaml` if desired).
- Direct aliases work anytime: `local-qwen4`, `local-abliterated`, `local-gemma4`, `local-inkling`, `local-nemochonk`, `local-glimmer`.

Smoke test (when `ubuntu-gpu` is idle):

```bash
curl http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"local-qwen4","messages":[{"role":"user","content":"Reply with OK"}]}'
```

---

## 3. Mac mini Terminal Status Dashboard

Check server health, active loaded model, GTX 1070 VRAM/temp/wattage, RAM + OS page cache, and `noca router status` in one table:

```bash
chmod +x ubuntu_gpu_status.sh
./ubuntu_gpu_status.sh

# Useful flags:
./ubuntu_gpu_status.sh --no-ssh    # HTTP + NOCA only (skip SSH metrics)
./ubuntu_gpu_status.sh --no-color  # Plain text output for logs/pipes
```

Overrides: `GPU_BASE_URL`, `SSH_HOST`, `CURL_TIMEOUT`, `SSH_TIMEOUT`.
