#!/usr/bin/env bash
# Section 4.2.2, the two controls of the gate (WLASL100, seed 379, gate ablation protocol: 2,000 epochs):
#   static gate: one learned vector shared by every clip (SiLT-style)     -> --gate_mode=static
#   no gate, feed-forward width 128 (spends the gate's parameters on the encoder) -> cls_only_pos, FF 128
# usage: bash scripts/train/controls_gate.sh [corpus ...]          (default: WLASL100)
source "$(dirname "$0")/common.sh"
for c in "${@:-WLASL100}"; do
  for corpus in $c; do
    run "ctl_${corpus}_staticgate" "$corpus" signert 379 $ABLATION --gate_mode=static
    run "ctl_${corpus}_nogate_ffn128" "$corpus" cls_only_pos 379 $ABLATION --dim_feedforward_encoder=128
  done
done
