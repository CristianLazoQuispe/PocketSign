#!/usr/bin/env bash
# Table 6, mean +- sd over seeds: PocketSign with seeds 379-381 (LSA64: 379-382) and the four baselines with
# seeds 379-381, on LSP-132, WLASL100 and LSA64. Table 2 reports the best seed of each cell.
# usage: bash scripts/train/table6_seeds.sh [corpus ...]           (default: LSP-132 WLASL100 LSA64)
source "$(dirname "$0")/common.sh"
for c in "${@:-LSP-132 WLASL100 LSA64}"; do
  for corpus in $c; do
    seeds="379 380 381"; [ "$corpus" = "LSA64" ] && pseeds="379 380 381 382" || pseeds="$seeds"
    for s in $pseeds; do run "pocketsign_${corpus}_s${s}" "$corpus" signert "$s" $POCKET; done
    for model in spoter silt gcn_bert pose_tgcn; do
      for s in $seeds; do
        recipe=$BASELINE; [ "$corpus" = "LSA64" ] && [ "$s" != 379 ] && recipe=$BASELINE_LSA64_X
        run "${model}_${corpus}_s${s}" "$corpus" "$model" "$s" $recipe
      done
    done
  done
done
