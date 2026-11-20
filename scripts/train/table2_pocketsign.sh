#!/usr/bin/env bash
# Table 2, PocketSign row: one run per corpus, the seed of the run the table reports.
#   WLASL100 79.46 (seed 380), MSASL100 77.94 (379), LSP-132 81.28 (381), LSA64 99.69 (382).
# usage: bash scripts/train/table2_pocketsign.sh [corpus ...]      (default: all four)
source "$(dirname "$0")/common.sh"
declare -A SEED=([WLASL100]=380 [MSASL100]=379 [LSP-132]=381 [LSA64]=382)
for c in "${@:-WLASL100 MSASL100 LSP-132 LSA64}"; do
  for corpus in $c; do run "pocketsign_${corpus}_s${SEED[$corpus]}" "$corpus" signert "${SEED[$corpus]}" $POCKET; done
done
