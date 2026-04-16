#!/bin/bash
# setup_colab.sh — Idempotent Colab setup for apartment-twin (gsplat + deps)

set -e

# ── gsplat repo (for examples/) ──────────────────────────────────────────────
if [ ! -d "gsplat" ]; then
  git clone https://github.com/nerfstudio-project/gsplat.git
else
  echo "gsplat repo already cloned, skipping."
fi

# ── gsplat from PyPI (JIT compile mode) ──────────────────────────────────────
pip install gsplat 2>/dev/null || pip install gsplat
echo "✓ gsplat installed"

# ── example requirements ─────────────────────────────────────────────────────
pip install -r gsplat/examples/requirements.txt

# ── additional deps ──────────────────────────────────────────────────────────
pip install plyfile tqdm pyyaml Pillow open3d

# ── GPU / CUDA info ──────────────────────────────────────────────────────────
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "no GPU detected")
VRAM_MB=$(python3 -c "import torch; print(torch.cuda.get_device_properties(0).total_mem // (1024**2))" 2>/dev/null || echo "0")
VRAM_GB=$(( VRAM_MB / 1024 ))
CUDA_VERSION=$(python3 -c "import torch; print(torch.version.cuda)" 2>/dev/null || echo "n/a")

echo "✓ GPU: ${GPU_NAME} | VRAM: ${VRAM_GB} GB | CUDA: ${CUDA_VERSION}"

# ── Estimated training time (30k iterations) ─────────────────────────────────
if echo "$GPU_NAME" | grep -qi "A100"; then
  EST="~8 min"
elif echo "$GPU_NAME" | grep -qi "V100"; then
  EST="~18 min"
elif echo "$GPU_NAME" | grep -qi "T4"; then
  EST="~35 min"
else
  EST="unknown (unrecognized GPU)"
fi

echo "✓ Estimated training time: ${EST} (30k iterations)"
