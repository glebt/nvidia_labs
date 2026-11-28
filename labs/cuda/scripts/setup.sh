#!/usr/bin/env bash
set -euo pipefail
echo "Checking CUDA tools..."
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; else echo "nvidia-smi not available"; fi
if command -v nvcc >/dev/null 2>&1; then nvcc --version; else echo "nvcc not found; toolkit/compiler may be absent"; fi
if ! command -v rustc >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
if [ -f "$HOME/.cargo/env" ]; then source "$HOME/.cargo/env"; fi
python3 -m pip install --user --upgrade pip
# This wheel targets CUDA 12; adjust if the instance uses another CUDA major version.
python3 -m pip install --user cupy-cuda12x
echo "Setup complete."
