#!/bin/bash
# Full training pipeline: crop -> VQ-VAE -> tokenize -> transformer.
#
#   bash scripts/train.sh            # everything
#   bash scripts/train.sh vqvae      # one stage: crop | vqvae | tokenize | transformer
#
# Reads DATA_ROOT / CKPT_ROOT (and PY_PNM_OLD) from .env if present.
set -e
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
PY=${PY_PNM_OLD:-python}
STAGE=${1:-all}
run() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

if run crop; then
    echo "[crop] 64^3 sub-volumes (stride 28) and 128^3 windows (stride 25)"
    $PY -m lpu3dnet.data.crop_patches --size 64  --stride 28 --out sub_vol
    $PY -m lpu3dnet.data.crop_patches --size 128 --stride 25 --out sub_vol_large
fi
if run vqvae; then
    echo "[vqvae] training the VQ-VAE (checkpoints -> \$CKPT_ROOT/vqvae)"
    $PY -m lpu3dnet.train.train_vqgan
fi
if run tokenize; then
    echo "[tokenize] encoding the 128^3 windows with the VQ-VAE (epoch 25)"
    $PY -m lpu3dnet.data.tokenize --epoch 25
fi
if run transformer; then
    echo "[transformer] training the transformer (checkpoints -> \$CKPT_ROOT/transformer)"
    $PY -m lpu3dnet.train.train_transformer
fi
