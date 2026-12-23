#!/usr/bin/env bash
# Sleek 1-command Mac mini status dashboard for ubuntu-gpu (GTX 1070 + llama-swap)
# and the local NVIDIA NOCA model router.
#
# Usage:
#   ./ubuntu_gpu_status.sh            # Single snapshot
#   ./ubuntu_gpu_status.sh --no-ssh   # Skip SSH nvidia-smi / free check
#   ./ubuntu_gpu_status.sh --no-color # Disable ANSI colors
#
# Environment overrides:
#   GPU_BASE_URL=http://ubuntu-gpu.local:8080
#   SSH_HOST=ubuntu-gpu
#   CURL_TIMEOUT=5
#   SSH_TIMEOUT=5

set -u

GPU_BASE_URL="${GPU_BASE_URL:-http://ubuntu-gpu.local:8080}"
GPU_BASE_URL="${GPU_BASE_URL%/}"
SSH_HOST="${SSH_HOST:-ubuntu-gpu}"
CURL_TIMEOUT="${CURL_TIMEOUT:-8}"
SSH_TIMEOUT="${SSH_TIMEOUT:-5}"
SKIP_SSH=0
USE_COLOR=1

if [[ -z "$SSH_HOST" || "$SSH_HOST" == -* || "$SSH_HOST" =~ [[:space:]] ]]; then
  printf 'Invalid SSH_HOST: %s\n' "$SSH_HOST" >&2
  exit 2
fi
if [[ ! "$GPU_BASE_URL" =~ ^https?://[^[:space:]]+$ ]]; then
  printf 'Invalid GPU_BASE_URL (must be http:// or https://): %s\n' "$GPU_BASE_URL" >&2
  exit 2
fi

if [ ! -t 1 ]; then
  USE_COLOR=0
fi

for arg in "$@"; do
  case "$arg" in
    --no-ssh)   SKIP_SSH=1 ;;
    --no-color) USE_COLOR=0 ;;
    -h|--help)
      sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$arg" >&2
      exit 2
      ;;
  esac
done

if [ "$USE_COLOR" -eq 1 ]; then
  C_RESET=$'\033[0m'
  C_BOLD=$'\033[1m'
  C_DIM=$'\033[2m'
  C_GREEN=$'\033[32m'
  C_YELLOW=$'\033[33m'
  C_RED=$'\033[31m'
  C_CYAN=$'\033[36m'
else
  C_RESET=''
  C_BOLD=''
  C_DIM=''
  C_GREEN=''
  C_YELLOW=''
  C_RED=''
  C_CYAN=''
fi

# Print one table row with fixed visible widths (label: 18, status: 10, detail: 46)
# Args: label, status_text, status_color, detail
print_row() {
  local label="$1"
  local status="$2"
  local color="$3"
  local detail="$4"
  # Truncate detail cleanly to fit 46 visible chars
  if [ "${#detail}" -gt 46 ]; then
    detail="${detail:0:43}..."
  fi
  printf '│ %-18s │ %s%-10s%s │ %-46s │\n' "$label" "$color" "$status" "$C_RESET" "$detail"
}

print_sep() {
  local left="$1" mid="$2" right="$3" fill="─"
  local l1="" l2="" l3="" i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do l1="${l1}${fill}"; done
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do l2="${l2}${fill}"; done
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48; do l3="${l3}${fill}"; done
  printf '%s%s%s%s%s%s%s\n' "$left" "$l1" "$mid" "$l2" "$mid" "$l3" "$right"
}

# Helper: curl preferring IPv4 (avoids macOS .local mDNS IPv6 Happy-Eyeballs 5s stalls)
# Falls back to default IP stack if -4 fails (e.g. IPv6-only target).
curl_http() {
  local out rc
  out=$(curl -4 "$@" 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ]; then
    out=$(curl "$@" 2>/dev/null)
    rc=$?
  fi
  printf '%s' "$out"
  return "$rc"
}

# 1. Check /v1/models on llama-swap
ACTIVE_BASE_URL="$GPU_BASE_URL"
MODELS_URL="${ACTIVE_BASE_URL}/v1/models"
MODELS_STATUS="DOWN"
MODELS_COLOR="$C_RED"
MODELS_DETAIL="unreachable (${GPU_BASE_URL})"
MODEL_COUNT=0
MODELS_LIST=""

MODELS_RESP=$(curl_http -sS --connect-timeout "$CURL_TIMEOUT" --max-time "$CURL_TIMEOUT" -w $'\n%{http_code}\n%{time_total}' -- "$MODELS_URL")
CURL_RC=$?

# Fallback: if mDNS hostname timed out and SSH is enabled, resolve remote IPv4 dynamically
if [ "$CURL_RC" -ne 0 ] && [ "$SKIP_SSH" -eq 0 ]; then
  RESOLVED_IP=$(ssh -o BatchMode=yes -o ConnectTimeout="$SSH_TIMEOUT" -- "$SSH_HOST" \
    "ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\") {print \$(i+1); exit}}'" 2>/dev/null | tr -d '[:space:]')
  if [ -n "$RESOLVED_IP" ]; then
    FALLBACK_URL=$(ACTIVE_BASE_URL="$GPU_BASE_URL" RESOLVED_IP="$RESOLVED_IP" python3 -c '
import ipaddress, os, urllib.parse
u = urllib.parse.urlparse(os.environ["ACTIVE_BASE_URL"])
ip = str(ipaddress.IPv4Address(os.environ["RESOLVED_IP"]))
port = f":{u.port}" if u.port else ""
print(f"{u.scheme}://{ip}{port}{u.path}")
' 2>/dev/null || true)
    if [ -n "$FALLBACK_URL" ]; then
      FALLBACK_RESP=$(curl -4 -sS --connect-timeout "$CURL_TIMEOUT" --max-time "$CURL_TIMEOUT" -w $'\n%{http_code}\n%{time_total}' -- "${FALLBACK_URL}/v1/models" 2>/dev/null)
      if [ $? -eq 0 ] && [ -n "$FALLBACK_RESP" ]; then
        ACTIVE_BASE_URL="$FALLBACK_URL"
        MODELS_RESP="$FALLBACK_RESP"
        CURL_RC=0
      fi
    fi
  fi
fi

if [ "$CURL_RC" -eq 0 ] && [ -n "$MODELS_RESP" ]; then
  TIME_TOTAL=$(printf '%s\n' "$MODELS_RESP" | tail -n 1)
  HTTP_CODE=$(printf '%s\n' "$MODELS_RESP" | tail -n 2 | head -n 1)
  BODY=$(printf '%s\n' "$MODELS_RESP" | sed '$d' | sed '$d')

  if [ "$HTTP_CODE" = "200" ]; then
    PARSED=$(printf '%s' "$BODY" | python3 -c '
import json, re, sys
clean = lambda s: re.sub(r"[\x00-\x1f\x7f]", "", str(s))
try:
    d = json.load(sys.stdin)
    if not isinstance(d, dict) or not isinstance(d.get("data"), list):
        raise ValueError("invalid payload")
    ids = [clean(m.get("id", "?")) for m in d["data"] if isinstance(m, dict)]
    print(f"OK|{len(ids)}|" + ", ".join(ids))
except Exception:
    print("ERR|0|")
' 2>/dev/null || printf 'ERR|0|')
    PARSE_OK="${PARSED%%|*}"
    REST="${PARSED#*|}"
    MODEL_COUNT="${REST%%|*}"
    MODELS_LIST="${REST#*|}"
    LAT_MS=$(TIME_TOTAL="${TIME_TOTAL:-0}" python3 -c 'import os; print("{:.0f}".format(float(os.environ.get("TIME_TOTAL", 0)) * 1000))' 2>/dev/null || printf '?')
    if [ "$PARSE_OK" = "OK" ]; then
      MODELS_STATUS="UP"
      MODELS_COLOR="$C_GREEN"
      MODELS_DETAIL="${MODEL_COUNT} models (HTTP 200, ${LAT_MS} ms)"
    else
      MODELS_STATUS="ERR"
      MODELS_COLOR="$C_YELLOW"
      MODELS_DETAIL="invalid JSON from /v1/models"
    fi
  else
    MODELS_STATUS="ERR"
    MODELS_COLOR="$C_YELLOW"
    MODELS_DETAIL="HTTP ${HTTP_CODE} from /v1/models"
  fi
fi

# 2. Check active loaded model via llama-swap /running endpoint (no SSH needed)
ACTIVE_STATUS="IDLE"
ACTIVE_COLOR="$C_CYAN"
ACTIVE_DETAIL="none loaded"

RUNNING_BODY=$(curl_http -sfS --connect-timeout "$CURL_TIMEOUT" --max-time "$CURL_TIMEOUT" -- "${ACTIVE_BASE_URL}/running" || true)
if [ -n "$RUNNING_BODY" ]; then
  RUNNING_PARSED=$(printf '%s' "$RUNNING_BODY" | python3 -c '
import json, re, sys
clean = lambda s: re.sub(r"[\x00-\x1f\x7f]", "", str(s))
try:
    d = json.load(sys.stdin)
    items = d.get("running", []) if isinstance(d, dict) else []
    if not items:
        print("IDLE|none loaded (llama-swap /running)")
    else:
        names = []
        for it in items:
            if not isinstance(it, dict):
                continue
            m = clean(it.get("model", "?"))
            st = clean(it.get("state", "ready"))
            names.append(f"{m} ({st})")
        print("LOADED|" + ", ".join(names))
except Exception:
    print("UNKNOWN|")
' 2>/dev/null || printf 'UNKNOWN|')
  ACTIVE_STATUS="${RUNNING_PARSED%%|*}"
  ACTIVE_DETAIL="${RUNNING_PARSED#*|}"
  if [ "$ACTIVE_STATUS" = "LOADED" ]; then
    ACTIVE_COLOR="$C_GREEN"
  elif [ "$ACTIVE_STATUS" = "IDLE" ]; then
    ACTIVE_COLOR="$C_CYAN"
  else
    ACTIVE_STATUS="?"
    ACTIVE_COLOR="$C_YELLOW"
    ACTIVE_DETAIL="could not parse /running"
  fi
elif [ "$MODELS_STATUS" != "UP" ]; then
  ACTIVE_STATUS="N/A"
  ACTIVE_COLOR="$C_DIM"
  ACTIVE_DETAIL="server unreachable"
else
  ACTIVE_STATUS="?"
  ACTIVE_COLOR="$C_YELLOW"
  ACTIVE_DETAIL="/running unavailable (try SSH check)"
fi

# 3. Check GPU (nvidia-smi), RAM (free -m), and llama-server process via SSH
GPU_STATUS="SKIP"
GPU_COLOR="$C_DIM"
GPU_DETAIL="--no-ssh specified"

VRAM_STATUS="SKIP"
VRAM_COLOR="$C_DIM"
VRAM_DETAIL="--no-ssh specified"

THERM_STATUS="SKIP"
THERM_COLOR="$C_DIM"
THERM_DETAIL="--no-ssh specified"

RAM_STATUS="SKIP"
RAM_COLOR="$C_DIM"
RAM_DETAIL="--no-ssh specified"

CACHE_STATUS="SKIP"
CACHE_COLOR="$C_DIM"
CACHE_DETAIL="--no-ssh specified"

if [ "$SKIP_SSH" -eq 0 ]; then
  SSH_OUT=$(ssh -o BatchMode=yes -o ConnectTimeout="$SSH_TIMEOUT" -- "$SSH_HOST" '
    nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || echo "GPU_ERR"
    echo "---SPLIT---"
    free -m | awk "/^Mem:/ {print \$3,\$2,\$6,\$7}" 2>/dev/null || echo "RAM_ERR"
    echo "---SPLIT---"
    pgrep -af "llama-server" 2>/dev/null | head -n 1 || true
  ' 2>/dev/null)
  SSH_RC=$?

  if [ "$SSH_RC" -ne 0 ] || [ -z "$SSH_OUT" ]; then
    GPU_STATUS="ERR"
    GPU_COLOR="$C_RED"
    GPU_DETAIL="SSH failed (${SSH_HOST})"
    VRAM_STATUS="ERR"
    VRAM_COLOR="$C_RED"
    VRAM_DETAIL="SSH failed (${SSH_HOST})"
    THERM_STATUS="ERR"
    THERM_COLOR="$C_RED"
    THERM_DETAIL="SSH failed (${SSH_HOST})"
    RAM_STATUS="ERR"
    RAM_COLOR="$C_RED"
    RAM_DETAIL="SSH failed (${SSH_HOST})"
    CACHE_STATUS="ERR"
    CACHE_COLOR="$C_RED"
    CACHE_DETAIL="SSH failed (${SSH_HOST})"
  else
    SSH_PARSED=$(printf '%s' "$SSH_OUT" | python3 -c '
import re, sys
raw = sys.stdin.read()
parts = [p.strip() for p in raw.split("---SPLIT---")]
gpu_line = parts[0] if len(parts) > 0 else "GPU_ERR"
ram_line = parts[1] if len(parts) > 1 else "RAM_ERR"
proc_line = parts[2] if len(parts) > 2 else ""

def fmt_gib(mib):
    return f"{mib/1024:.1f}"

if gpu_line == "GPU_ERR" or "," not in gpu_line:
    print("GPU|ERR|nvidia-smi failed")
    print("VRAM|ERR|unavailable")
    print("THERM|ERR|unavailable")
else:
    cols = [c.strip() for c in gpu_line.split(",")]
    name = cols[0].replace("NVIDIA GeForce ", "")
    v_used = int(float(cols[1])) if cols[1] not in ("", "[N/A]") else 0
    v_tot = int(float(cols[2])) if cols[2] not in ("", "[N/A]") else 1
    temp = cols[3]
    pwr = cols[4]
    util = cols[5]
    pct = (v_used * 100.0) / max(v_tot, 1)
    v_state = "HIGH" if pct >= 96 else ("WARM" if pct >= 50 else "OK")
    print(f"GPU|OK|{name} (util {util}%)")
    print(f"VRAM|{v_state}|{v_used} / {v_tot} MiB ({pct:.0f}%)")
    t_val = int(float(temp)) if temp not in ("", "[N/A]") else -1
    t_state = "HOT" if t_val >= 80 else "OK"
    pwr_s = f"{float(pwr):.1f} W" if pwr not in ("", "[N/A]") else "N/A"
    print(f"THERM|{t_state}|{temp} C | {pwr_s}")

if ram_line == "RAM_ERR" or len(ram_line.split()) < 4:
    print("RAM|ERR|free -m failed")
    print("CACHE|ERR|unavailable")
else:
    r_used, r_tot, r_cache, r_avail = [int(x) for x in ram_line.split()[:4]]
    r_pct = (r_used * 100.0) / max(r_tot, 1)
    r_state = "HIGH" if r_pct >= 90 else "OK"
    print(f"RAM|{r_state}|{fmt_gib(r_used)} / {fmt_gib(r_tot)} GiB ({fmt_gib(r_avail)} avail)")
    print(f"CACHE|OK|{fmt_gib(r_cache)} GiB OS page cache")

if proc_line:
    m = re.search(r"-m\s+(\S+)", proc_line)
    if m:
        model_file = m.group(1).rsplit("/", 1)[-1]
        print(f"PROC|{model_file}")
' 2>/dev/null)

    while IFS='|' read -r key st det; do
      case "$key" in
        GPU)
          GPU_STATUS="$st"; GPU_DETAIL="$det"
          if [ "$st" = "OK" ]; then GPU_COLOR="$C_GREEN"; else GPU_COLOR="$C_RED"; fi
          ;;
        VRAM)
          VRAM_STATUS="$st"; VRAM_DETAIL="$det"
          if [ "$st" = "HIGH" ]; then VRAM_COLOR="$C_YELLOW"
          elif [ "$st" = "WARM" ]; then VRAM_COLOR="$C_CYAN"
          elif [ "$st" = "OK" ]; then VRAM_COLOR="$C_GREEN"
          else VRAM_COLOR="$C_RED"; fi
          ;;
        THERM)
          THERM_STATUS="$st"; THERM_DETAIL="$det"
          if [ "$st" = "HOT" ]; then THERM_COLOR="$C_RED"
          elif [ "$st" = "OK" ]; then THERM_COLOR="$C_GREEN"
          else THERM_COLOR="$C_RED"; fi
          ;;
        RAM)
          RAM_STATUS="$st"; RAM_DETAIL="$det"
          if [ "$st" = "HIGH" ]; then RAM_COLOR="$C_YELLOW"
          elif [ "$st" = "OK" ]; then RAM_COLOR="$C_GREEN"
          else RAM_COLOR="$C_RED"; fi
          ;;
        CACHE)
          CACHE_STATUS="$st"; CACHE_DETAIL="$det"
          if [ "$st" = "OK" ]; then CACHE_COLOR="$C_CYAN"; else CACHE_COLOR="$C_RED"; fi
          ;;
        PROC)
          if [ "$ACTIVE_STATUS" = "?" ] && [ -n "$st" ]; then
            ACTIVE_STATUS="LOADED"
            ACTIVE_COLOR="$C_GREEN"
            ACTIVE_DETAIL="$st"
          fi
          ;;
      esac
    done <<< "$SSH_PARSED"
  fi
fi

# 4. Check local NVIDIA NOCA router status
NOCA_STATUS="MISSING"
NOCA_COLOR="$C_DIM"
NOCA_DETAIL="noca CLI not found on PATH"

NOCA_BIN=$(command -v noca 2>/dev/null || true)
if [ -z "$NOCA_BIN" ] && [ -x "$HOME/.local/bin/noca" ]; then
  NOCA_BIN="$HOME/.local/bin/noca"
fi

if [ -n "$NOCA_BIN" ]; then
  NOCA_OUT=$("$NOCA_BIN" router status 2>&1)
  NOCA_RC=$?
  NOCA_ONE_LINE=$(printf '%s\n' "$NOCA_OUT" | tr '\n' ' ' | sed 's/  */ /g; s/^ //; s/ $//')
  if [ "$NOCA_RC" -eq 0 ]; then
    if printf '%s' "$NOCA_ONE_LINE" | grep -qiE 'not running|unhealthy|stopped|down|failed'; then
      NOCA_STATUS="DOWN"
      NOCA_COLOR="$C_YELLOW"
    elif printf '%s' "$NOCA_ONE_LINE" | grep -qiE 'running|healthy|\bup\b|\bok\b|listening'; then
      NOCA_STATUS="UP"
      NOCA_COLOR="$C_GREEN"
    else
      NOCA_STATUS="OK"
      NOCA_COLOR="$C_CYAN"
    fi
    NOCA_DETAIL="${NOCA_ONE_LINE:-router healthy}"
  else
    NOCA_STATUS="DOWN"
    NOCA_COLOR="$C_YELLOW"
    NOCA_DETAIL="${NOCA_ONE_LINE:-not running}"
  fi
fi

NOW_TS=$(date '+%Y-%m-%d %H:%M:%S %Z')

# Render dashboard table
print_sep "┌" "─" "┐"
printf '│ %s%-80s%s │\n' "$C_BOLD" "ubuntu-gpu Status Dashboard   ($NOW_TS)" "$C_RESET"
print_sep "├" "┬" "┤"
printf '│ %s%-18s%s │ %s%-10s%s │ %s%-46s%s │\n' \
  "$C_BOLD" "Component" "$C_RESET" \
  "$C_BOLD" "Status" "$C_RESET" \
  "$C_BOLD" "Details" "$C_RESET"
print_sep "├" "┼" "┤"
print_row "llama-swap API" "$MODELS_STATUS" "$MODELS_COLOR" "$MODELS_DETAIL"
print_row "Active Model" "$ACTIVE_STATUS" "$ACTIVE_COLOR" "$ACTIVE_DETAIL"
print_row "GPU Device" "$GPU_STATUS" "$GPU_COLOR" "$GPU_DETAIL"
print_row "VRAM Usage" "$VRAM_STATUS" "$VRAM_COLOR" "$VRAM_DETAIL"
print_row "Temp / Power" "$THERM_STATUS" "$THERM_COLOR" "$THERM_DETAIL"
print_row "System RAM" "$RAM_STATUS" "$RAM_COLOR" "$RAM_DETAIL"
print_row "Page Cache" "$CACHE_STATUS" "$CACHE_COLOR" "$CACHE_DETAIL"
print_row "NOCA Router" "$NOCA_STATUS" "$NOCA_COLOR" "$NOCA_DETAIL"
print_sep "└" "┴" "┘"

if [ "$MODEL_COUNT" -gt 0 ] && [ -n "$MODELS_LIST" ]; then
  printf '%sModels:%s %s\n' "$C_DIM" "$C_RESET" "$MODELS_LIST"
fi
