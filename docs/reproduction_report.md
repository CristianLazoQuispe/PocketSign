# Reproduction report: released weights to the paper's numbers

This report checks one claim: with **only** the public Hugging Face releases and this repository's code, every
released model gives the number the paper prints. The run started from empty data and output folders and
downloaded everything it used:

- weights: `CristianLazoQuispe/PocketSign-models`, revision `73e2114`: 70 `model.pth` files and
  `onnx/pocketsign_WLASL100.onnx`, all sha256-checked against `MANIFEST.csv`;
- data: the `Test` split of `CristianLazoQuispe/LSP-132-pose` (LSP-132) and of
  `CristianLazoQuispe/pose-action-recognition` (WLASL100, MSASL100, LSA64; the 135-point files are cut to the 96
  keypoints by `scripts/data/select_96_from_135.py`).

Command (one GPU, 504 s; the tables below are its `--report` output):

```bash
python scripts/eval/reproduce_paper.py --table all --report outputs/eval/reproduction_report.md
```

Environment: torch 2.2.1 + CUDA 12.1, onnxruntime 1.19.2, statsmodels 0.14.4. We also scored two legacy runs and
the MSASL100 SPOTER* run on CPU, and they give the same top-1.

## Summary

| Group | Models | Result |
|---|---:|---|
| PocketSign, its ablations and controls, SPOTER*, SiLT* (padding masked, deterministic) | 41 | 40 exact (tolerance 0.01) against the manifest and, where printed, the paper; 1 off by one test clip (MSASL100 SPOTER*, note 2) |
| Table 4 WLASL100 / MSASL100, earlier code version (`legacy_*`) | 8 | all 8 give the **printed paper number** exactly; 4 of them differ from the manifest's `metric_top1` (note 1) |
| Section 4.4 checkpoint (`interpretability_029b3184`) | 1 | exact (81.40), and every Section 4.4 / Figure 3-4 statistic reproduced |
| GCN-BERT*, Pose-TGCN* (random 50-frame crop) | 20 | 19 within the range of 30 crops (5 of them exact at crop seed 379); 1 just below that range (note 3) |
| Released ONNX export vs the PyTorch weights | 1 | max logit difference 5.7e-06, same argmax on all 258 WLASL100 test clips |

Tables 2, 3 and 4 and Section 4.2.2: every PocketSign cell is exact, and so is every Table 4 cell. Table 6: every
PocketSign, SPOTER* and SiLT* mean +- sd is exact, within the rounding of the printed sd. The graph-baseline rows
change with the crop (note 3).

## Notes

1. **Table 4, `legacy_*` runs.** The earlier code version averaged padded frames in the gate and in mean-pooling,
   so a clip's score depends on which clips share its batch. Scored the way that code scored them
   (`--legacy-pad-pooling 1`, test batch 64 = the training batch size), all eight give the printed numbers:
   73.26 / 80.23 / 74.42 / 83.72 (WLASL100) and 78.47 / 82.56 / 81.77 / 84.94 (MSASL100). For four of these runs,
   the manifest's `metric_top1` and the `weights.test_top1_rescored_original_code` field of `config.json` (72.87,
   79.84, 77.81, 84.81) come from a different evaluation batching. With test batch 32, this code gives 72.87,
   79.84, 84.81 and 77.94. The Table 4 numbers are therefore correct as printed. The release metadata of those
   four runs is what needs updating.
2. **MSASL100 SPOTER\* (`b_msasl100_spoter`): 68.69 against 68.56 (1 of 757 clips).** Like the original SPOTER,
   the decoder has no memory mask and so it attends to padded frames. Its score therefore also depends on the
   batching: 68.69 at batch 64 or 128 (GPU and CPU), 68.43 at batch 32, 64.99 at batch 1. The other 11 SPOTER*
   runs are exact. For this run the original test pass cannot be reproduced down to the last clip. The Table 2
   cell (68.56) is the score the run itself logged on the test set.
3. **Graph baselines.** GCN-BERT* and Pose-TGCN* take a random 50-frame crop of every longer clip, which covers
   60-88% of the test clips. In the original test pass the crop came from the RNG state that training left behind,
   and that state cannot be replayed. Over 30 crops (seeds 379-408), a model's top-1 varies by 1.3-4.4 points.
   The released value falls within that range for 19 of 20 runs. The exception is LSP-132 Pose-TGCN* seed 380
   (used only in Table 6): its 77.13 is 4 clips below the lowest of the 30 crops (77.55-79.15). As a result, the
   Table 6 graph rows reproduce only up to the crop. For example, LSP-132 Pose-TGCN* gives 79.36 +- 0.59 at crop
   seed 379, against the printed 78.76 +- 1.60. Every Table 2 cell of a graph model falls within its crop range.
4. **Parameters (Table 5).** The rebuilt trainable counts match the printed values to 0.01M. In the graph
   baselines' `config.json`, the `num_parameters` field counts the whole state dict, fixed buffers included
   (GCN-BERT* 1,878,244, Pose-TGCN* 5,174,997). The trainable counts are 1,875,934 and 3,600,556.
5. **ONNX.** The released export takes a fixed `[1, 55, 192]` input (the browser benchmark). Each WLASL100 test clip
   was cropped or zero-padded to 55 frames and fed to both the ONNX model and the seed-379 PyTorch weights
   (`v2_wlasl100_bucket`). Their outputs agree to within 5.7e-06. The 76.74 top-1 at this fixed length is not a
   paper number: the paper's 77.91 uses the full clip.
6. **Not reproduced here:** the Uni-Sign rows of Table 3, whose weights are not released (see `scripts/unisign/`),
   and the latency columns of Table 5, which depend on the machine (`scripts/eval/latency_bench.py`).

## Tables

### Table 2 (top-1 / top-5)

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
| MSASL100 | spoter | b_msasl100_spoter | 68.56 / 86.00 | 68.69 / 86.00 |  | DIFFERS |
| WLASL100 | gcn_bert | b_wlasl100_gcn_bert_s381 | 74.42 / 91.47 | 74.03 / 91.86 | 75.00 [74.03, 76.36] | in crop range |
| WLASL100 | pocketsign | v2_wlasl100_bucket_s380 | 79.46 / 94.96 | 79.46 / 94.96 |  | exact |
| WLASL100 | pose_tgcn | b_wlasl100_pose_tgcn_s380 | 78.29 / 90.70 | 78.29 / 91.86 | 78.44 [77.52, 79.84] | exact |
| WLASL100 | silt | b_wlasl100_silt | 72.09 / 91.09 | 72.09 / 91.09 |  | exact |
| WLASL100 | spoter | v5_wlasl100_spoter | 70.54 / 89.92 | 70.54 / 89.92 |  | exact |

### Table 3 (top-1)

| Corpus | Model | Run | Paper | Manifest | Reproduced | Legacy padding | Status |
|---|---|---|---|---|---|---|---|
| LSA64 | pocketsign | fo_lsa64_pocket_s382 | 99.69 | 99.69 | 99.69 |  | exact |
| LSP-132 | pocketsign | fo_p132_pocket_s381 | 81.28 | 81.28 | 81.28 |  | exact |

### Table 4 (top-1)

| Corpus | Model | Run | Paper | Manifest | Reproduced | Legacy padding | Status |
|---|---|---|---|---|---|---|---|
| LSA64 | ablation_cls_gate | fo_lsa64_t6_cls_gate | 100.00 | 100.00 | 100.00 |  | exact |
| LSA64 | ablation_cls_nogate | fo_lsa64_t6_cls | 100.00 | 100.00 | 100.00 |  | exact |
| LSA64 | ablation_meanpool_gate | fo_lsa64_t6_meanpool_gate | 99.38 | 99.38 | 99.38 |  | exact |
| LSA64 | ablation_meanpool_nogate | fo_lsa64_t6_meanpool | 98.75 | 98.75 | 98.75 |  | exact |
| LSP-132 | ablation_cls_gate | fo_p132_t6_cls_gate | 80.74 | 80.74 | 80.74 |  | exact |
| LSP-132 | ablation_cls_nogate | fo_p132_t6_cls | 80.53 | 80.53 | 80.53 |  | exact |
| LSP-132 | ablation_meanpool_gate | fo_p132_t6_meanpool_gate | 79.47 | 79.47 | 79.47 |  | exact |
| LSP-132 | ablation_meanpool_nogate | fo_p132_t6_meanpool | 75.53 | 75.53 | 75.53 |  | exact |
| MSASL100 | ablation_cls_gate | legacy_5202e7a9 | 84.94 | 84.81 | 84.94 | yes | = paper (manifest differs) |
| MSASL100 | ablation_cls_nogate | legacy_77aaa66a | 81.77 | 81.77 | 81.77 | yes | exact |
| MSASL100 | ablation_meanpool_gate | legacy_25e9eb41 | 82.56 | 82.56 | 82.56 | yes | exact |
| MSASL100 | ablation_meanpool_nogate | legacy_a0673b25 | 78.47 | 77.81 | 78.47 | yes | = paper (manifest differs) |
| WLASL100 | ablation_cls_gate | legacy_707b2795 | 83.72 | 83.72 | 83.72 | yes | exact |
| WLASL100 | ablation_cls_nogate | legacy_75928b0a | 74.42 | 74.42 | 74.42 | yes | exact |
| WLASL100 | ablation_meanpool_gate | legacy_e5928936 | 80.23 | 79.84 | 80.23 | yes | = paper (manifest differs) |
| WLASL100 | ablation_meanpool_nogate | legacy_13bfb873 | 73.26 | 72.87 | 73.26 | yes | = paper (manifest differs) |

### Section 4.2.2 (top-1)

| Corpus | Model | Run | Paper | Manifest | Reproduced | Legacy padding | Status |
|---|---|---|---|---|---|---|---|
| WLASL100 | control_nogate_ffn128 | v5_ctl_wlasl100_nogate_ffn128 | 75.19 | 75.19 | 75.19 |  | exact |
| WLASL100 | control_static_gate | v5_ctl_wlasl100_staticgate | 77.91 | 77.91 | 77.91 |  | exact |

### Table 6 (mean +- sd of top-1 over seeds)

| Corpus | Model | Seeds | Paper | Manifest runs | Reproduced | Note |
|---|---|---|---|---|---|---|
| LSA64 | gcn_bert | 3 | 97.40 +- 0.48 | 97.40 +- 0.47 | 97.29 +- 0.65 | graph: crop 379 |
| LSA64 | pocketsign | 4 | 98.75 +- 0.77 | 98.75 +- 0.77 | 98.75 +- 0.77 |  |
| LSA64 | pose_tgcn | 3 | 98.85 +- 0.48 | 98.86 +- 0.48 | 98.02 +- 1.00 | graph: crop 379 |
| LSA64 | silt | 3 | 97.81 +- 1.36 | 97.82 +- 1.36 | 97.81 +- 1.36 |  |
| LSA64 | spoter | 3 | 95.62 +- 1.43 | 95.63 +- 1.44 | 95.62 +- 1.43 |  |
| LSP-132 | gcn_bert | 3 | 70.18 +- 1.20 | 70.18 +- 1.20 | 70.71 +- 0.69 | graph: crop 379 |
| LSP-132 | pocketsign | 3 | 81.06 +- 0.28 | 81.06 +- 0.29 | 81.06 +- 0.28 |  |
| LSP-132 | pose_tgcn | 3 | 78.76 +- 1.60 | 78.76 +- 1.60 | 79.36 +- 0.59 | graph: crop 379 |
| LSP-132 | silt | 3 | 74.33 +- 0.53 | 74.33 +- 0.53 | 74.33 +- 0.54 |  |
| LSP-132 | spoter | 3 | 75.04 +- 2.28 | 75.03 +- 2.28 | 75.04 +- 2.28 |  |
| WLASL100 | gcn_bert | 3 | 70.28 +- 5.28 | 70.28 +- 5.28 | 69.77 +- 4.70 | graph: crop 379 |
| WLASL100 | pocketsign | 3 | 78.94 +- 0.89 | 78.94 +- 0.89 | 78.94 +- 0.90 |  |
| WLASL100 | pose_tgcn | 3 | 77.13 +- 1.40 | 77.13 +- 1.40 | 77.00 +- 1.61 | graph: crop 379 |
| WLASL100 | silt | 3 | 70.28 +- 1.95 | 70.28 +- 1.95 | 70.28 +- 1.95 |  |
| WLASL100 | spoter | 3 | 68.99 +- 1.78 | 68.99 +- 1.78 | 68.99 +- 1.78 |  |

### Table 5: parameters (WLASL100, 100-sign head)

| Model | Run | Paper | Rebuilt (trainable) | config.json num_parameters | Status |
|---|---|---|---|---|---|
| gcn_bert | b_wlasl100_gcn_bert_s381 | 1.88M | 1,875,934 | 1,878,244 | within 0.01M |
| pocketsign | v2_wlasl100_bucket | 0.61M | 615,076 | 615,076 | within 0.01M |
| pocketsign | v2_wlasl100_bucket_s380 | 0.61M | 615,076 | 615,076 | within 0.01M |
| pose_tgcn | b_wlasl100_pose_tgcn_s380 | 3.60M | 3,600,556 | 5,174,997 | within 0.01M |
| silt | b_wlasl100_silt | 1.07M | 1,064,740 | 1,064,740 | within 0.01M |
| spoter | v5_wlasl100_spoter | 1.07M | 1,064,548 | 1,064,548 | within 0.01M |

### Table 5: released ONNX export

| Check | Result |
|---|---|
| input | x [1, 55, 192] |
| WLASL100 test clips (cropped / zero-padded to the input length) | 258 |
| max abs(ONNX logits - PyTorch logits) | 5.72e-06 |
| argmax agreement | 100.00% |
| top-1 at fixed length, ONNX / PyTorch | 76.74 / 76.74 |

### Section 4.4, Figures 3-4 (ASL-LEX handedness)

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

### Every released model

| Run | Tables | Paper | Manifest | Reproduced | Top-5 | Graph crops: mean [min, max] | Params | Status |
|---|---|---|---|---|---|---|---|---|
| LSA64/ablation_cls_gate/fo_lsa64_t6_cls_gate | Table 4 | 100.00 | 100.00 | 100.00 | 100.00 |  | 608128 | exact |
| LSA64/ablation_cls_nogate/fo_lsa64_t6_cls | Table 4 | 100.00 | 100.00 | 100.00 | 100.00 |  | 534016 | exact |
| LSA64/ablation_meanpool_gate/fo_lsa64_t6_meanpool_gate | Table 4 | 99.38 | 99.38 | 99.38 | 100.00 |  | 607936 | exact |
| LSA64/ablation_meanpool_nogate/fo_lsa64_t6_meanpool | Table 4 | 98.75 | 98.75 | 98.75 | 100.00 |  | 533824 | exact |
| LSA64/gcn_bert/fo_lsa64_base_gcn_bert_s379 | Table 6 | - | 97.50 | 97.50 | 100.00 | 97.34 [96.25, 98.44] | 1862038 | exact |
| LSA64/gcn_bert/lsa64_base_gcn_bert_s380 | Table 6 | - | 96.88 | 96.56 | 99.69 | 96.65 [94.38, 98.75] | 1862038 | in crop range |
| LSA64/gcn_bert/lsa64_base_gcn_bert_s381 | Table 2; Table 6 | 97.81 | 97.81 | 97.81 | 99.69 | 97.39 [96.25, 98.75] | 1862038 | exact |
| LSA64/pocketsign/fo_lsa64_pocket_s379 | Table 6 | - | 98.75 | 98.75 | 100.00 |  | 608128 | exact |
| LSA64/pocketsign/fo_lsa64_pocket_s380 | Table 6 | - | 97.81 | 97.81 | 100.00 |  | 608128 | exact |
| LSA64/pocketsign/fo_lsa64_pocket_s381 | Table 6 | - | 98.75 | 98.75 | 99.69 |  | 608128 | exact |
| LSA64/pocketsign/fo_lsa64_pocket_s382 | Table 2; Table 3; Table 6 | 99.69 | 99.69 | 99.69 | 100.00 |  | 608128 | exact |
| LSA64/pose_tgcn/fo_lsa64_base_pose_tgcn_s379 | Table 2; Table 6 | 99.38 | 99.38 | 98.75 | 100.00 | 99.51 [98.75, 100.00] | 3593320 | in crop range |
| LSA64/pose_tgcn/lsa64_base_pose_tgcn_s380 | Table 6 | - | 98.44 | 98.44 | 99.69 | 98.77 [97.81, 99.69] | 3593320 | exact |
| LSA64/pose_tgcn/lsa64_base_pose_tgcn_s381 | Table 6 | - | 98.75 | 96.88 | 99.69 | 97.68 [95.94, 98.75] | 3593320 | in crop range |
| LSA64/silt/fo_lsa64_base_silt_s379 | Table 2; Table 6 | 99.38 | 99.38 | 99.38 | 100.00 |  | 1057792 | exact |
| LSA64/silt/lsa64_base_silt_s380 | Table 6 | - | 97.19 | 97.19 | 99.69 |  | 1057792 | exact |
| LSA64/silt/lsa64_base_silt_s381 | Table 6 | - | 96.88 | 96.88 | 99.69 |  | 1057792 | exact |
| LSA64/spoter/fo_lsa64_base_spoter_s379 | Table 2; Table 6 | 96.88 | 96.88 | 96.88 | 99.38 |  | 1057600 | exact |
| LSA64/spoter/lsa64_base_spoter_s380 | Table 6 | - | 95.94 | 95.94 | 99.38 |  | 1057600 | exact |
| LSA64/spoter/lsa64_base_spoter_s381 | Table 6 | - | 94.06 | 94.06 | 99.06 |  | 1057600 | exact |
| LSP-132/ablation_cls_gate/fo_p132_t6_cls_gate | Table 4 | 80.74 | 80.74 | 80.74 | 88.51 |  | 621252 | exact |
| LSP-132/ablation_cls_nogate/fo_p132_t6_cls | Table 4 | 80.53 | 80.53 | 80.53 | 87.45 |  | 547140 | exact |
| LSP-132/ablation_meanpool_gate/fo_p132_t6_meanpool_gate | Table 4 | 79.47 | 79.47 | 79.47 | 87.34 |  | 621060 | exact |
| LSP-132/ablation_meanpool_nogate/fo_p132_t6_meanpool | Table 4 | 75.53 | 75.53 | 75.53 | 85.32 |  | 546948 | exact |
| LSP-132/gcn_bert/fo_p132_base_gcn_bert_s379 | Table 6 | - | 69.89 | 70.74 | 85.32 | 70.44 [68.19, 71.28] | 1888286 | in crop range |
| LSP-132/gcn_bert/fo_p132_base_gcn_bert_s380 | Table 2; Table 6 | 71.49 | 71.49 | 71.38 | 85.11 | 71.60 [70.21, 72.98] | 1888286 | in crop range |
| LSP-132/gcn_bert/fo_p132_base_gcn_bert_s381 | Table 6 | - | 69.15 | 70.00 | 84.26 | 69.61 [68.30, 70.85] | 1888286 | in crop range |
| LSP-132/pocketsign/fo_p132_pocket_s379 | Table 6 | - | 80.74 | 80.74 | 87.23 |  | 621252 | exact |
| LSP-132/pocketsign/fo_p132_pocket_s380 | Table 6 | - | 81.17 | 81.17 | 86.49 |  | 621252 | exact |
| LSP-132/pocketsign/fo_p132_pocket_s381 | Table 2; Table 3; Table 6 | 81.28 | 81.28 | 81.28 | 86.91 |  | 621252 | exact |
| LSP-132/pose_tgcn/fo_p132_base_pose_tgcn_s379 | Table 6 | - | 78.83 | 79.47 | 85.96 | 79.00 [77.87, 80.00] | 3606988 | in crop range |
| LSP-132/pose_tgcn/fo_p132_base_pose_tgcn_s380 | Table 6 | - | 77.13 | 78.72 | 84.57 | 78.37 [77.55, 79.15] | 3606988 | DIFFERS |
| LSP-132/pose_tgcn/fo_p132_base_pose_tgcn_s381 | Table 2; Table 6 | 80.32 | 80.32 | 79.89 | 85.96 | 79.16 [78.09, 80.64] | 3606988 | in crop range |
| LSP-132/silt/fo_p132_base_silt_s379 | Table 6 | - | 74.26 | 74.26 | 84.89 |  | 1070916 | exact |
| LSP-132/silt/fo_p132_base_silt_s380 | Table 2; Table 6 | 74.89 | 74.89 | 74.89 | 84.79 |  | 1070916 | exact |
| LSP-132/silt/fo_p132_base_silt_s381 | Table 6 | - | 73.83 | 73.83 | 84.15 |  | 1070916 | exact |
| LSP-132/spoter/fo_p132_base_spoter_s379 | Table 6 | - | 75.53 | 75.53 | 85.00 |  | 1070724 | exact |
| LSP-132/spoter/fo_p132_base_spoter_s380 | Table 2; Table 6 | 77.02 | 77.02 | 77.02 | 84.79 |  | 1070724 | exact |
| LSP-132/spoter/fo_p132_base_spoter_s381 | Table 6 | - | 72.55 | 72.55 | 83.30 |  | 1070724 | exact |
| MSASL100/ablation_cls_gate/legacy_5202e7a9 | Table 4 | 84.94 | 84.81 | 84.94 | 93.39 |  | 3354148 | = paper (manifest differs) |
| MSASL100/ablation_cls_nogate/legacy_77aaa66a | Table 4 | 81.77 | 81.77 | 81.77 | 94.19 |  | 3280036 | exact |
| MSASL100/ablation_meanpool_gate/legacy_25e9eb41 | Table 4 | 82.56 | 82.56 | 82.56 | 93.00 |  | 3353956 | exact |
| MSASL100/ablation_meanpool_nogate/legacy_a0673b25 | Table 4 | 78.47 | 77.81 | 78.47 | 92.07 |  | 3279844 | = paper (manifest differs) |
| MSASL100/gcn_bert/b_msasl100_gcn_bert | Table 2 | 66.45 | 66.45 | 66.71 | 84.02 | 66.97 [65.79, 68.03] | 1875934 | in crop range |
| MSASL100/pocketsign/v2_msasl100_bucket | Table 2 | 77.94 | 77.94 | 77.94 | 91.02 |  | 615076 | exact |
| MSASL100/pose_tgcn/b_msasl100_pose_tgcn | Table 2 | 68.96 | 68.96 | 69.48 | 85.60 | 69.59 [68.43, 70.28] | 3600556 | in crop range |
| MSASL100/silt/b_msasl100_silt | Table 2 | 68.96 | 68.96 | 68.96 | 84.41 |  | 1064740 | exact |
| MSASL100/spoter/b_msasl100_spoter | Table 2 | 68.56 | 68.56 | 68.69 | 86.00 |  | 1064548 | DIFFERS |
| WLASL100/ablation_cls_gate/legacy_707b2795 | Table 4 | 83.72 | 83.72 | 83.72 | 94.19 |  | 615076 | exact |
| WLASL100/ablation_cls_nogate/legacy_75928b0a | Table 4 | 74.42 | 74.42 | 74.42 | 92.64 |  | 540964 | exact |
| WLASL100/ablation_meanpool_gate/legacy_e5928936 | Table 4 | 80.23 | 79.84 | 80.23 | 92.64 |  | 614884 | = paper (manifest differs) |
| WLASL100/ablation_meanpool_nogate/legacy_13bfb873 | Table 4 | 73.26 | 72.87 | 73.26 | 89.92 |  | 540772 | = paper (manifest differs) |
| WLASL100/control_nogate_ffn128/v5_ctl_wlasl100_nogate_ffn128 | Section 4.2.2 | 75.19 | 75.19 | 75.19 | 93.02 |  | 614884 | exact |
| WLASL100/control_static_gate/v5_ctl_wlasl100_staticgate | Section 4.2.2 | 77.91 | 77.91 | 77.91 | 93.80 |  | 541156 | exact |
| WLASL100/gcn_bert/b_wlasl100_gcn_bert_s380 | Table 6 | - | 64.34 | 64.73 | 88.76 | 65.22 [64.34, 65.89] | 1875934 | in crop range |
| WLASL100/gcn_bert/b_wlasl100_gcn_bert_s381 | Table 2; Table 6 | 74.42 | 74.42 | 74.03 | 91.86 | 75.00 [74.03, 76.36] | 1875934 | in crop range |
| WLASL100/gcn_bert/v5_wlasl100_gcn_bert | Table 6 | - | 72.09 | 70.54 | 88.37 | 71.55 [70.54, 72.48] | 1875934 | in crop range |
| WLASL100/pocketsign/interpretability_029b3184 | Fig3-4, Sec4.4 | - | 81.40 | 81.40 | 92.64 |  | 615076 | exact |
| WLASL100/pocketsign/v2_wlasl100_bucket | Table 5; Table 6 | - | 77.91 | 77.91 | 92.64 |  | 615076 | exact |
| WLASL100/pocketsign/v2_wlasl100_bucket_s380 | Table 2; Table 6 | 79.46 | 79.46 | 79.46 | 94.96 |  | 615076 | exact |
| WLASL100/pocketsign/v2_wlasl100_bucket_s381 | Table 6 | - | 79.46 | 79.46 | 94.19 |  | 615076 | exact |
| WLASL100/pose_tgcn/b_wlasl100_pose_tgcn | Table 6 | - | 75.58 | 75.19 | 91.86 | 75.81 [74.03, 77.13] | 3600556 | in crop range |
| WLASL100/pose_tgcn/b_wlasl100_pose_tgcn_s380 | Table 2; Table 6 | 78.29 | 78.29 | 78.29 | 91.86 | 78.44 [77.52, 79.84] | 3600556 | exact |
| WLASL100/pose_tgcn/b_wlasl100_pose_tgcn_s381 | Table 6 | - | 77.52 | 77.52 | 93.02 | 77.70 [76.74, 79.07] | 3600556 | exact |
| WLASL100/silt/b_wlasl100_silt | Table 2; Table 6 | 72.09 | 72.09 | 72.09 | 91.09 |  | 1064740 | exact |
| WLASL100/silt/b_wlasl100_silt_s380 | Table 6 | - | 68.22 | 68.22 | 88.37 |  | 1064740 | exact |
| WLASL100/silt/b_wlasl100_silt_s381 | Table 6 | - | 70.54 | 70.54 | 87.60 |  | 1064740 | exact |
| WLASL100/spoter/b_wlasl100_spoter_s380 | Table 6 | - | 67.05 | 67.05 | 87.21 |  | 1064548 | exact |
| WLASL100/spoter/b_wlasl100_spoter_s381 | Table 6 | - | 69.38 | 69.38 | 87.60 |  | 1064548 | exact |
| WLASL100/spoter/v5_wlasl100_spoter | Table 2; Table 6 | 70.54 | 70.54 | 70.54 | 89.92 |  | 1064548 | exact |
