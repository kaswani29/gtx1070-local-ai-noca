#!/usr/bin/env bash
# Wire NVIDIA NOCA (Open Computer Agent) on Apple Silicon macOS
# to a remote LAN llama-swap server (ubuntu-gpu.local:8080).
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export DOCKER_HOST="${DOCKER_HOST:-unix://$HOME/.docker/run/docker.sock}"

NOCA_TAG="${NOCA_TAG:-v0.0.1}"
GPU_BASE_URL="${GPU_BASE_URL:-http://ubuntu-gpu.local:8080}"
PLANNING_MODEL="${PLANNING_MODEL:-qwen4-35b-a3b}"
GENERAL_MODEL="${GENERAL_MODEL:-qwen4-35b-a3b}"

if [[ ! "${NOCA_TAG}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)*$ ]]; then
  echo "ERROR: Invalid NOCA_TAG format: ${NOCA_TAG}" >&2
  exit 1
fi

if ! command -v noca >/dev/null 2>&1; then
  echo "Installing NVIDIA NOCA ${NOCA_TAG}..."
  TMP_INSTALLER="$(mktemp -t noca-install.XXXXXX.sh)"
  trap 'rm -f "${TMP_INSTALLER}"' EXIT
  curl --proto '=https' --tlsv1.2 -fsSL \
    "https://github.com/NVIDIA/NOCA/releases/download/${NOCA_TAG}/install.sh" \
    -o "${TMP_INSTALLER}"
  NOCA_INSTALL_VERSION="${NOCA_TAG}" sh "${TMP_INSTALLER}"
  rm -f "${TMP_INSTALLER}"
  trap - EXIT
fi

if ! command -v cosign >/dev/null 2>&1; then
  echo "Installing cosign via Homebrew..."
  brew install cosign
fi

echo "Starting NOCA OpenShell gateway..."
noca gateway start
noca gateway status

echo "Configuring local model router -> ${GPU_BASE_URL}..."
noca router provider create --name ubuntu-gpu --type local --base-url "${GPU_BASE_URL}" 2>/dev/null || \
  noca router provider update ubuntu-gpu --base-url "${GPU_BASE_URL}"

noca router route add --alias noca/planning --provider ubuntu-gpu --model "${PLANNING_MODEL}" --timeout 300 2>/dev/null || \
  noca router route update noca/planning --provider ubuntu-gpu --model "${PLANNING_MODEL}" --timeout 300

noca router route add --alias noca/general --provider ubuntu-gpu --model "${GENERAL_MODEL}" --timeout 300 2>/dev/null || \
  noca router route update noca/general --provider ubuntu-gpu --model "${GENERAL_MODEL}" --timeout 300

noca router start
noca router status

echo "Registering local macOS target (mac-mini) and linking OpenShell sandbox (mac-agent)..."
noca vm add local --name mac-mini 2>/dev/null || true
noca sandbox create --name mac-agent 2>/dev/null || true
noca sandbox link mac-agent mac-mini 2>/dev/null || true

echo ""
echo "Done! Note: For full desktop GUI control on macOS, grant Screen Recording & Accessibility to:"
echo "  $HOME/.noca/services/0.0.1/computer_controller"
echo "Then run:"
echo "  noca task start mac-agent --task-id demo-1 --query \"Open the browser and check example.com\""
