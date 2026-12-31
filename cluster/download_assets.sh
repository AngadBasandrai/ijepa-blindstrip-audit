#!/usr/bin/env bash
set -euo pipefail

# Usage: bash download_assets.sh /Data1/$USER/ijepa_audit
# Run on login node (if internet available) or locally before scp/WinSCP.
DATA_ROOT="${1:?Usage: bash download_assets.sh <DATA_ROOT>}"
mkdir -p "$DATA_ROOT/raw_ckpts" "$DATA_ROOT/slim_ckpts" "$DATA_ROOT/data" "$DATA_ROOT/results"

echo "=== Downloading COCO val2017 (~0.8 GB) ==="
if [ ! -d "$DATA_ROOT/data/val2017" ]; then
  curl -L -C - -o "$DATA_ROOT/data/val2017.zip" http://images.cocodataset.org/zips/val2017.zip
  unzip -q "$DATA_ROOT/data/val2017.zip" -d "$DATA_ROOT/data/"
  rm -f "$DATA_ROOT/data/val2017.zip"
else
  echo "val2017 already exists, skipping."
fi

dl_if_missing() {
  local url="$1"
  local out="$2"
  if [ -s "$out" ]; then
    echo "Exists: $out ($(du -h "$out" | cut -f1))"
  else
    echo "Downloading: $url -> $out"
    curl -L -C - -o "$out" "$url"
  fi
}

echo "=== Downloading I-JEPA checkpoints (academic / CC BY-NC 4.0) ==="
dl_if_missing "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar" "$DATA_ROOT/raw_ckpts/IN1K-vit.h.14-300e.pth.tar"
dl_if_missing "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.16-448px-300e.pth.tar" "$DATA_ROOT/raw_ckpts/IN1K-vit.h.16-448px-300e.pth.tar"
dl_if_missing "https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.h.14-900e.pth.tar" "$DATA_ROOT/raw_ckpts/IN22K-vit.h.14-900e.pth.tar"
dl_if_missing "https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar" "$DATA_ROOT/raw_ckpts/IN22K-vit.g.16-600e.pth.tar"

echo "=== Downloading MAE ViT-H/14 control checkpoint ==="
dl_if_missing "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_huge.pth" "$DATA_ROOT/raw_ckpts/mae_pretrain_vit_huge.pth"

echo "=== Done. Storage usage ==="
du -sh "$DATA_ROOT/raw_ckpts" "$DATA_ROOT/data/val2017"
