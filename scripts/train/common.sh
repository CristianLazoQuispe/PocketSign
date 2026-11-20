#!/usr/bin/env bash
# Shared recipe of the paper's training runs (copied from the run scripts that produced Tables 2, 4 and 6).
# Sourced by the table_*.sh scripts. Environment:
#   PYTHON   interpreter with the `train` extra installed (default: python)
#   DRY_RUN  1 = print the commands instead of running them
#   CUDA_VISIBLE_DEVICES  as usual; every run uses one GPU
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python}"

# Common to every paper run: AdamW lr 1e-3 / wd 1e-3, cosine to 1e-6 over the epoch budget, label smoothing 0.2,
# class-weighted loss (default --loss_weighted_factor=2), batch 64, 3 spatial + 3 temporal augmentations, mixup,
# is_right_dominant=1 (no flip; random non-dominant region drop), early stopping with patience 800 on the
# 80-epoch moving average of validation accuracy, checkpoint at the minimum 80-epoch moving average of val loss.
COMMON="--use_wandb=0 --draw_points=0 --resume=0 --early_stopping_patience=800 \
--lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --optimizer=adamw \
--train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 --use_mixup=1"
ARCH="--hidden_dim=192 --num_heads=4 --num_layers_1=3 --dim_feedforward_encoder=64"

# PocketSign, Tables 2 and 6: 6,000-epoch budget, batches grouped by clip length.
POCKET="$COMMON $ARCH --epochs=6000 --bucket_by_length=1"
# Baselines trained from scratch (SPOTER*, SiLT*, GCN-BERT*, Pose-TGCN*), Tables 2 and 6: same recipe without
# length grouping (a no-op for the two graph models, which read fixed 50-frame clips).
BASELINE="$COMMON $ARCH --num_layers_2=3 --dim_feedforward_decoder=64 --epochs=6000"
# LSA64 baselines, seeds 380 / 381 (Table 6; GCN-BERT* s381 is also the Table 2 cell): trained later in a
# separate checkout with flip augmentation on and length grouping (their run_lsa64.sh); seed 379 used BASELINE.
BASELINE_LSA64_X="$BASELINE --is_right_dominant=0 --bucket_by_length=1"
# Gate ablation, Table 4 (LSP-132, LSA64): the earlier protocol, 2,000 epochs, no length grouping.
ABLATION="$COMMON $ARCH --epochs=2000"

corpus_args() { "$PYTHON" "$REPO/scripts/train/corpus_args.py" "$1"; }

# run <experiment_name> <corpus> <model_name> <seed> <recipe flags...>
run() {
  local name=$1 corpus=$2 model=$3 seed=$4; shift 4
  local cmd=("$PYTHON" "$REPO/scripts/train.py" "--experiment_name=$name" "--model_name=$model" "--seed=$seed")
  # shellcheck disable=SC2207
  cmd+=($(corpus_args "$corpus")) ; cmd+=($@)
  if [ "${DRY_RUN:-0}" = "1" ]; then echo "${cmd[*]}"; return 0; fi
  echo "[$(date '+%F %T')] start $name ($model on $corpus, seed $seed)"
  "${cmd[@]}"
  echo "[$(date '+%F %T')] done  $name"
}
