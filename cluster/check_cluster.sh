#!/usr/bin/env bash
set -euo pipefail

echo "=== Host & User ==="
hostname
whoami
pwd

echo ""
echo "=== Disk Space (/Data* and HOME) ==="
df -h ~ /Data* 2>/dev/null || df -h ~

echo ""
echo "=== MIG GPUs (nvidia-smi -L) ==="
nvidia-smi -L || echo "nvidia-smi failed on this node"

echo ""
echo "=== GPU Memory / Active Processes ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || true

echo ""
echo "=== Conda Check ==="
if [ -f /apps/compilers/anaconda3/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /apps/compilers/anaconda3/etc/profile.d/conda.sh
  conda info --envs
else
  echo "WARNING: /apps/compilers/anaconda3/etc/profile.d/conda.sh not found"
fi

echo ""
echo "=== Internet Check (dl.fbaipublicfiles.com & cocodataset.org) ==="
curl -sI --max-time 10 https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar | head -n 5 || echo "NO INTERNET to dl.fbaipublicfiles.com"
echo "---"
curl -sI --max-time 10 http://images.cocodataset.org/zips/val2017.zip | head -n 5 || echo "NO INTERNET to cocodataset.org"
