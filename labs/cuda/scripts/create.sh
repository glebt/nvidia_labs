#!/usr/bin/env bash
set -euo pipefail
INSTANCE_NAME="${1:-nvidialab-cuda}"
GPU_NAME="${2:-L40S}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v brev >/dev/null 2>&1; then
  echo "Brev CLI not found. Install it and run 'brev login' first." >&2
  exit 1
fi
echo "Creating ${INSTANCE_NAME} with GPU filter ${GPU_NAME}"
brev create "${INSTANCE_NAME}" --gpu-name "${GPU_NAME}" --startup-script "@${SCRIPT_DIR}/setup.sh"
echo "Connect with: brev shell ${INSTANCE_NAME}"
