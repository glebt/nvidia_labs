#!/usr/bin/env bash
set -euo pipefail
INSTANCE_NAME="${1:-nvidialab-cuda}"
if ! command -v brev >/dev/null 2>&1; then echo "Brev CLI not found." >&2; exit 1; fi
echo "Stopping (suspending) ${INSTANCE_NAME}"
brev stop "${INSTANCE_NAME}"
echo "Stopped. Storage persists; storage charges may still apply."
