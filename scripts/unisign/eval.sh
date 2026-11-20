#!/usr/bin/env bash
# Score a Uni-Sign checkpoint on the test split: writes test_tmp_pres.txt / test_tmp_refs.txt in <out_dir>,
# which scripts/eval/paired_stats.py reads for the per-clip comparison with PocketSign.
# Environment: UNISIGN_DIR, UNISIGN_PYTHON, POCKETSIGN_UNISIGN_DATA (see finetune.sh)
# usage: bash scripts/unisign/eval.sh <checkpoint.pth> <out_dir> [gpu=0]
set -euo pipefail
CKPT=$(realpath "$1"); OUT=$(realpath -m "$2"); GPU=${3:-0}
: "${UNISIGN_DIR:?set UNISIGN_DIR}" "${POCKETSIGN_UNISIGN_DATA:?set POCKETSIGN_UNISIGN_DATA}"
PY=${UNISIGN_PYTHON:-python}
mkdir -p "$OUT"; cd "$UNISIGN_DIR"
export POCKETSIGN_UNISIGN_DATA
"$PY" -m deepspeed.launcher.runner --include "localhost:$GPU" --master_port "2957$GPU" fine_tuning.py \
  --batch-size 8 --dataset WLASL --task ISLR --finetune "$CKPT" --eval --output_dir "$OUT"
