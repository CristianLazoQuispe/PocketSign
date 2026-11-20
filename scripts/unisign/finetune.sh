#!/usr/bin/env bash
# Fine-tune Uni-Sign (pose only, ISLR) on one corpus, as in Table 3.
# Recipe: from Uni-Sign's CSL stage-1 weights, AdamW lr 3e-4, batch 8, deepspeed, one GPU.
#   PROTOCOL=original  20 epochs, Uni-Sign's published ISLR recipe
#   PROTOCOL=ours      cosine schedule over 2,000 epochs stopped after epoch 200 (POCKETSIGN_STOP_EPOCH), saving
#                      rule_checkpoint.pth at the minimum 80-epoch moving average of dev loss (PocketSign's rule)
# Environment:
#   UNISIGN_DIR              clone of Uni-Sign at the commit in THIRD_PARTY.md, with unisign_pocketsign.patch applied
#   UNISIGN_PYTHON           interpreter of Uni-Sign's environment (default: python)
#   UNISIGN_STAGE1           path to csl_stage1_weight.pth (Uni-Sign release)
#   POCKETSIGN_UNISIGN_DATA  corpus folder written by scripts/data/make_unisign_inputs.py
#   POCKETSIGN_MT5           mT5-base folder (default: Uni-Sign's ./pretrained_weight/mt5-base)
# usage: bash scripts/unisign/finetune.sh <output_dir> [seed=42] [gpu=0]
set -euo pipefail
OUT=$(realpath -m "$1"); SEED=${2:-42}; GPU=${3:-0}; PROTOCOL=${PROTOCOL:-ours}
: "${UNISIGN_DIR:?set UNISIGN_DIR}" "${UNISIGN_STAGE1:?set UNISIGN_STAGE1}" "${POCKETSIGN_UNISIGN_DATA:?set POCKETSIGN_UNISIGN_DATA}"
PY=${UNISIGN_PYTHON:-python}
case $PROTOCOL in
  original) EPOCHS=20;   unset POCKETSIGN_STOP_EPOCH || true ;;
  ours)     EPOCHS=2000; export POCKETSIGN_STOP_EPOCH=${POCKETSIGN_STOP_EPOCH:-200} ;;
  *) echo "PROTOCOL must be original or ours"; exit 1 ;;
esac
mkdir -p "$OUT"; cd "$UNISIGN_DIR"
export POCKETSIGN_UNISIGN_DATA
"$PY" -m deepspeed.launcher.runner --include "localhost:$GPU" --master_port "296$GPU$((SEED % 10))" fine_tuning.py \
  --batch-size 8 --gradient-accumulation-steps 1 --epochs "$EPOCHS" --opt AdamW --lr 3e-4 \
  --dataset WLASL --task ISLR --seed "$SEED" --finetune "$UNISIGN_STAGE1" --output_dir "$OUT"
