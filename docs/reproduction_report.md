# Reproduction report

Paper values against the values reproduced from the public releases only (weights from
`CristianLazoQuispe/PocketSign-models`, sha256-checked against `MANIFEST.csv`; test splits from
`CristianLazoQuispe/LSP-132-pose` and `CristianLazoQuispe/pose-action-recognition`). To regenerate it (one GPU,
about 10 minutes; `--device cpu` also works):

```bash
python scripts/eval/reproduce_paper.py --table all --report outputs/eval/reproduction_report.md
```

Status: **exact** = same value to 0.01. **in crop range** = GCN-BERT* and Pose-TGCN* read a random 50-frame crop of
longer clips; the paper value lies within the range over 30 crop seeds (379-408), and Table 6 graph rows are
reported at crop seed 379.

Environment of this report: GPU, torch 2.2.1, test batch 64. SPOTER* and SiLT* scores depend on the test batch size
(their decoder attends to the padded frames); the paper numbers are at batch 64.

Known difference: MSASL100 SPOTER* (Table 2) gives 68.69 against the paper's 68.56 (1 of 757 test clips). On
another device or torch version, MSASL100 SPOTER* and SiLT* can move by one test clip and the graph-baseline crop
ranges change.

Not re-scored: the Uni-Sign_CSL rows of Table 3 (their released metric is compared with the paper; score them with
`scripts/unisign/eval.sh`). Not covered: the latency columns of Table 5, which depend on the machine
(`scripts/eval/latency_bench.py`).

## Table 2 (top-1 / top-5)

| Corpus | Model | Run | Paper | Reproduced | Graph crops: mean [min, max] | Status |
|---|---|---|---|---|---|---|
| LSA64 | gcn_bert | lsa64_base_gcn_bert_s381 | 97.81 / 99.38 | 97.81 / 99.69 | 97.39 [96.25, 98.75] | exact |
| LSA64 | pocketsign | fo_lsa64_pocket_s382 | 99.69 / 100.00 | 99.69 / 100.00 |  | exact |
| LSA64 | pose_tgcn | fo_lsa64_base_pose_tgcn_s379 | 99.38 / 100.00 | 98.75 / 100.00 | 99.51 [98.75, 100.00] | in crop range |
| LSA64 | silt | fo_lsa64_base_silt_s379 | 99.38 / 100.00 | 99.38 / 100.00 |  | exact |
| LSA64 | spoter | fo_lsa64_base_spoter_s379 | 96.88 / 99.38 | 96.88 / 99.38 |  | exact |
| LSP-132 | gcn_bert | fo_p132_base_gcn_bert_s380 | 71.49 / 85.11 | 71.38 / 85.11 | 71.60 [70.21, 72.98] | in crop range |
| LSP-132 | pocketsign | fo_p132_pocket_s381 | 81.28 / 86.91 | 81.28 / 86.91 |  | exact |
| LSP-132 | pose_tgcn | fo_p132_base_pose_tgcn_s381 | 80.32 / 85.64 | 79.89 / 85.96 | 79.16 [78.09, 80.64] | in crop range |
| LSP-132 | silt | fo_p132_base_silt_s380 | 74.89 / 84.79 | 74.89 / 84.79 |  | exact |
| LSP-132 | spoter | fo_p132_base_spoter_s380 | 77.02 / 84.79 | 77.02 / 84.79 |  | exact |
| MSASL100 | gcn_bert | b_msasl100_gcn_bert | 66.45 / 83.88 | 66.71 / 84.02 | 66.97 [65.79, 68.03] | in crop range |
| MSASL100 | pocketsign | v2_msasl100_bucket | 77.94 / 91.02 | 77.94 / 91.02 |  | exact |
| MSASL100 | pose_tgcn | b_msasl100_pose_tgcn | 68.96 / 86.00 | 69.48 / 85.60 | 69.59 [68.43, 70.28] | in crop range |
| MSASL100 | silt | b_msasl100_silt | 68.96 / 84.41 | 68.96 / 84.41 |  | exact |
| MSASL100 | spoter | b_msasl100_spoter | 68.56 / 86.00 | 68.69 / 86.00 |  | differs by 1 clip |
| WLASL100 | gcn_bert | b_wlasl100_gcn_bert_s381 | 74.42 / 91.47 | 74.03 / 91.86 | 75.00 [74.03, 76.36] | in crop range |
| WLASL100 | pocketsign | v2_wlasl100_bucket_s380 | 79.46 / 94.96 | 79.46 / 94.96 |  | exact |
| WLASL100 | pose_tgcn | b_wlasl100_pose_tgcn_s380 | 78.29 / 90.70 | 78.29 / 91.86 | 78.44 [77.52, 79.84] | exact |
| WLASL100 | silt | b_wlasl100_silt | 72.09 / 91.09 | 72.09 / 91.09 |  | exact |
| WLASL100 | spoter | v5_wlasl100_spoter | 70.54 / 89.92 | 70.54 / 89.92 |  | exact |

## Table 3 (top-1)

| Corpus | Model | Run | Paper | Reproduced | Status |
|---|---|---|---|---|---|
| LSA64 | pocketsign | fo_lsa64_pocket_s382 | 99.69 | 99.69 | exact |
| LSP-132 | pocketsign | fo_p132_pocket_s381 | 81.28 | 81.28 | exact |

## Table 3: Uni-Sign_CSL (released metric, not re-scored; see scripts/unisign/eval.sh)

| Corpus | Model | Run | Paper | Released |
|---|---|---|---|---|
| LSA64 | unisign_csl | original_protocol_20ep_s42 | 96.25 | 96.25 |
| LSA64 | unisign_csl | our_criterion_2000ep | 96.25 | 96.25 |
| LSP-132 | unisign_csl | original_protocol_20ep_s42 | 81.49 | 81.49 |
| LSP-132 | unisign_csl | our_criterion_s42 | 82.87 | 82.87 |

## Table 4 (top-1)

| Corpus | Model | Run | Paper | Reproduced | Status |
|---|---|---|---|---|---|
| LSA64 | ablation_cls_gate | fo_lsa64_t6_cls_gate | 100.00 | 100.00 | exact |
| LSA64 | ablation_cls_nogate | fo_lsa64_t6_cls | 100.00 | 100.00 | exact |
| LSA64 | ablation_meanpool_gate | fo_lsa64_t6_meanpool_gate | 99.38 | 99.38 | exact |
| LSA64 | ablation_meanpool_nogate | fo_lsa64_t6_meanpool | 98.75 | 98.75 | exact |
| LSP-132 | ablation_cls_gate | fo_p132_t6_cls_gate | 80.74 | 80.74 | exact |
| LSP-132 | ablation_cls_nogate | fo_p132_t6_cls | 80.53 | 80.53 | exact |
| LSP-132 | ablation_meanpool_gate | fo_p132_t6_meanpool_gate | 79.47 | 79.47 | exact |
| LSP-132 | ablation_meanpool_nogate | fo_p132_t6_meanpool | 75.53 | 75.53 | exact |
| MSASL100 | ablation_cls_gate | legacy_5202e7a9 | 84.94 | 84.94 | exact |
| MSASL100 | ablation_cls_nogate | legacy_77aaa66a | 81.77 | 81.77 | exact |
| MSASL100 | ablation_meanpool_gate | legacy_25e9eb41 | 82.56 | 82.56 | exact |
| MSASL100 | ablation_meanpool_nogate | legacy_a0673b25 | 78.47 | 78.47 | exact |
| WLASL100 | ablation_cls_gate | legacy_707b2795 | 83.72 | 83.72 | exact |
| WLASL100 | ablation_cls_nogate | legacy_75928b0a | 74.42 | 74.42 | exact |
| WLASL100 | ablation_meanpool_gate | legacy_e5928936 | 80.23 | 80.23 | exact |
| WLASL100 | ablation_meanpool_nogate | legacy_13bfb873 | 73.26 | 73.26 | exact |

## Section 4.2.2 (top-1)

| Corpus | Model | Run | Paper | Reproduced | Status |
|---|---|---|---|---|---|
| WLASL100 | control_nogate_ffn128 | v5_ctl_wlasl100_nogate_ffn128 | 75.19 | 75.19 | exact |
| WLASL100 | control_static_gate | v5_ctl_wlasl100_staticgate | 77.91 | 77.91 | exact |

## Table 6 (mean ± sd of top-1 over seeds)

| Corpus | Model | Seeds | Paper | Reproduced | Note |
|---|---|---|---|---|---|
| LSA64 | gcn_bert | 3 | 97.40 ± 0.48 | 97.29 ± 0.65 | graph: crop 379 |
| LSA64 | pocketsign | 4 | 98.75 ± 0.77 | 98.75 ± 0.77 |  |
| LSA64 | pose_tgcn | 3 | 98.85 ± 0.48 | 98.02 ± 1.00 | graph: crop 379 |
| LSA64 | silt | 3 | 97.81 ± 1.36 | 97.81 ± 1.36 |  |
| LSA64 | spoter | 3 | 95.62 ± 1.43 | 95.62 ± 1.43 |  |
| LSP-132 | gcn_bert | 3 | 70.18 ± 1.20 | 70.71 ± 0.69 | graph: crop 379 |
| LSP-132 | pocketsign | 3 | 81.06 ± 0.28 | 81.06 ± 0.28 |  |
| LSP-132 | pose_tgcn | 3 | 78.76 ± 1.60 | 79.36 ± 0.59 | graph: crop 379 |
| LSP-132 | silt | 3 | 74.33 ± 0.53 | 74.33 ± 0.54 |  |
| LSP-132 | spoter | 3 | 75.04 ± 2.28 | 75.04 ± 2.28 |  |
| WLASL100 | gcn_bert | 3 | 70.28 ± 5.28 | 69.77 ± 4.70 | graph: crop 379 |
| WLASL100 | pocketsign | 3 | 78.94 ± 0.89 | 78.94 ± 0.90 |  |
| WLASL100 | pose_tgcn | 3 | 77.13 ± 1.40 | 77.00 ± 1.61 | graph: crop 379 |
| WLASL100 | silt | 3 | 70.28 ± 1.95 | 70.28 ± 1.95 |  |
| WLASL100 | spoter | 3 | 68.99 ± 1.78 | 68.99 ± 1.78 |  |

## Table 5: parameters (WLASL100, 100-sign head)

| Model | Run | Paper | Reproduced (trainable) | Status |
|---|---|---|---|---|
| gcn_bert | b_wlasl100_gcn_bert_s381 | 1.88M | 1,875,934 | within 0.01M |
| pocketsign | v2_wlasl100_bucket | 0.61M | 615,076 | within 0.01M |
| pocketsign | v2_wlasl100_bucket_s380 | 0.61M | 615,076 | within 0.01M |
| pose_tgcn | b_wlasl100_pose_tgcn_s380 | 3.60M | 3,600,556 | within 0.01M |
| silt | b_wlasl100_silt | 1.07M | 1,064,740 | within 0.01M |
| spoter | v5_wlasl100_spoter | 1.07M | 1,064,548 | within 0.01M |

## Table 5: released ONNX export

The released export (fixed `[1, 55, 192]` input) against the PyTorch weights of `v2_wlasl100_bucket`; the
fixed-length top-1 is a consistency check, not a paper number.

| Check | Result |
|---|---|
| input | x [1, 55, 192] |
| WLASL100 test clips (cropped / zero-padded to the input length) | 258 |
| max abs(ONNX logits - PyTorch logits) | 5.72e-06 |
| argmax agreement | 100.00% |
| top-1 at fixed length, ONNX / PyTorch | 76.74 / 76.74 |

## Section 4.4, Figures 3-4 (ASL-LEX handedness)

| Quantity | Paper | Reproduced |
|---|---|---|
| unambiguous signs (one- / two-handed) | 84 (43 / 41) | 84 (43 / 41) |
| 4-region model: non-dominant hand p | 0.005 | 0.0048 |
| 4-region model: other regions p | >= 0.14 | 0.141 |
| LR test, 4 regions vs non-dominant hand (3 df) | p = 0.06 | chi2 7.51, p = 0.057 |
| non-dominant hand weight, one- / two-handed | 0.19 / 0.45 | 0.193 / 0.452 |
| AUC of the non-dominant hand weight | 0.91 | 0.908 |
| LOO accuracy vs majority class | 80% vs 51% | 79.8% vs 51.2% |
| Figure 3: CANDY / PAINT left-hand share | 0.01 / 0.41 | 0.006 / 0.407 |
| test top-1 of the checkpoint | - | 81.40 |
