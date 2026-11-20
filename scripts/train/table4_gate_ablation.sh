#!/usr/bin/env bash
# Table 4, gate ablation on LSP-132 and LSA64: two readouts x with/without the keypoint gate, seed 379,
# the earlier protocol (2,000 epochs, no length grouping).
#   mean-pooling / no gate  -> encoder_only_pos          mean-pooling / gate -> encoder_only_pos_attmap
#   CLS token    / no gate  -> cls_only_pos              CLS token    / gate -> signert (= PocketSign)
# The WLASL100 and MSASL100 rows of Table 4 come from an earlier code version whose runs are not part of this
# release (see docs/reproduce.md); running this script on them uses the same recipe but is not those runs.
# usage: bash scripts/train/table4_gate_ablation.sh [corpus ...]   (default: LSP-132 LSA64)
source "$(dirname "$0")/common.sh"
for c in "${@:-LSP-132 LSA64}"; do
  for corpus in $c; do
    for model in encoder_only_pos encoder_only_pos_attmap cls_only_pos signert; do
      run "t4_${corpus}_${model}" "$corpus" "$model" 379 $ABLATION
    done
  done
done
