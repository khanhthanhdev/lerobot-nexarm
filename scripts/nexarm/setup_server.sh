#!/usr/bin/env bash
# One-step server setup for TurboVLA on NexArm.
# Run on fresh GPU machine (Ubuntu/Debian)

set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"

if [ "$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)" -lt 1 ]; then
    echo "No NVIDIA GPU found (nvidia-smi -L lists none); install the NVIDIA driver first." >&2
    exit 1
fi

echo "=== [1/4] Installing / Updating uv package manager ==="
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo "=== [2/4] Syncing locked Python environment with training extras ==="
uv sync --locked --extra test --extra dev --extra core_scripts --extra training --extra nexarm --extra intelrealsense --extra turbovla

echo "=== [3/4] Verifying dependencies and health ==="
uv run python examples/nexarm/setup_turbovla.py --check-only

echo "=== [4/4] Downloading foundational backbones (DINOv3 and BERT) ==="
uv run python examples/nexarm/setup_turbovla.py --download-backbones

echo "=========================================================="
echo "Server setup complete! Ready to train TurboVLA on NexArm."
echo "=========================================================="
