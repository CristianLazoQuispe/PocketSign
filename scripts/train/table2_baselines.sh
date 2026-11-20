#!/usr/bin/env bash
# Table 2, rows SPOTER*, SiLT*, GCN-BERT*, Pose-TGCN*: the best of the seeds of Table 6 for each cell
# (MSASL100: one run per model, seed 379). The seed of each reported cell is listed in configs/paper_runs.yaml.
# usage: bash scripts/train/table2_baselines.sh [corpus ...]      (default: all four)
source "$(dirname "$0")/common.sh"
declare -A SEED=(
  [WLASL100/spoter]=379 [WLASL100/silt]=379 [WLASL100/gcn_bert]=381 [WLASL100/pose_tgcn]=380
  [MSASL100/spoter]=379 [MSASL100/silt]=379 [MSASL100/gcn_bert]=379 [MSASL100/pose_tgcn]=379
  [LSP-132/spoter]=380  [LSP-132/silt]=380  [LSP-132/gcn_bert]=380  [LSP-132/pose_tgcn]=381
  [LSA64/spoter]=379    [LSA64/silt]=379    [LSA64/gcn_bert]=381    [LSA64/pose_tgcn]=379
)
for c in "${@:-WLASL100 MSASL100 LSP-132 LSA64}"; do
  for corpus in $c; do
    for model in spoter silt gcn_bert pose_tgcn; do
      s=${SEED[$corpus/$model]}
      recipe=$BASELINE; [ "$corpus" = "LSA64" ] && [ "$s" != 379 ] && recipe=$BASELINE_LSA64_X
      run "${model}_${corpus}_s${s}" "$corpus" "$model" "$s" $recipe
    done
  done
done
