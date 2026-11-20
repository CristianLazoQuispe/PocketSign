# Reproducing the paper

Every number of the paper comes from a training run whose name, seed and result are listed in
`configs/paper_runs.yaml`. The released weights (`CristianLazoQuispe/PocketSign-models`, folder
`<corpus>/<model>/<run>/`) keep that run name. Below, for each table: the command that trains it and the command
that scores it.

Before you start: [installation.md](installation.md), then put the data in place ([data.md](data.md)).
Commands are run from the repository root; set `DRY_RUN=1` to print a training script's commands without
running them, and `PYTHON=` to choose the interpreter.

## One command: from the released weights to the paper's numbers

```bash
pip install -e ".[train,hf,onnx]"
python scripts/eval/reproduce_paper.py --table 2          # or 3, 4, 4.2.2, 5, 6, 4.4, several, or all
python scripts/eval/reproduce_paper.py --table all --report outputs/eval/reproduction_report.md
```

The script needs nothing but the two Hugging Face releases and this code. It downloads the weights of the selected
tables (`CristianLazoQuispe/PocketSign-models`, sha256-checked against `MANIFEST.csv`) and the test split of each
corpus they use (`CristianLazoQuispe/LSP-132-pose`, or the 135-point `CristianLazoQuispe/pose-action-recognition`
files cut to 96 keypoints by `scripts/data/select_96_from_135.py`), re-scores every released `model.pth` with
`evaluate_checkpoint.py`, and prints, run by run and cell by cell, the paper's number next to the reproduced one:

- every run: test top-1 against the manifest's `metric_top1` (the run's own `final_metrics.json`) and, where the
  paper prints that run, against the paper; Table 6: mean +- sd over the released seeds;
- Table 5: parameter counts, and the released ONNX export (`onnx/pocketsign_WLASL100.onnx`) against the PyTorch
  weights it was exported from, on every WLASL100 test clip;
- `4.4`: `asllex_handedness.py` on the released interpretability checkpoint (Section 4.4, Figures 3-4).

`--table all` scores the 70 released models in under 10 minutes on one GPU (`--device cpu` works too). The result
of a full run from a clean download is in [reproduction_report.md](reproduction_report.md). Two kinds of run are
scored differently, both decided by the run's own `config.json`:

- **Earlier code version** (Table 4 WLASL100 / MSASL100, `legacy_*`): the gate and mean-pooling of that code
  averaged padded frames too, so a clip's prediction depends on which clips share its batch. They are scored with
  `--legacy-pad-pooling 1` and the training batch size, 64 (`--batch-size`, the default); with that, all eight
  give the printed number.
- **Graph baselines** (GCN-BERT*, Pose-TGCN*): they read a random 50-frame crop of every longer clip. The crop of
  the original test pass came from the RNG state at the end of training and cannot be replayed, so each is scored
  with `--crop-seeds` crops (default 30, seeds 379, 380, ...) and the released value is checked against that range.

## The common recipe

Every run goes through `scripts/train.py`, the command-line equivalent of the original training script (same
flags, same defaults). `scripts/train/common.sh` holds the recipe of the paper:

- AdamW, learning rate 1e-3, weight decay 1e-3, cosine schedule to 1e-6 over the epoch budget, batch 64,
  label smoothing 0.2, gradient clipping 0.5, mixed precision on GPU;
- class-weighted cross-entropy (weights from the validation label counts);
- augmentation: 3 spatial + 3 temporal, Gaussian noise, non-dominant region drop, mixup from epoch 10;
- 6,000-epoch budget with early stopping (80-epoch moving average of validation accuracy, patience 800);
- the reported checkpoint is the epoch with the lowest 80-epoch moving average of validation loss
  (`checkpoint_best_loss_model_meanw.pth`); its test accuracy is `test_loss_Per-Inst Top-1` in
  `final_metrics.json`.

A run writes to `${PS_OUTPUT_ROOT}/checkpoints/<experiment_name>/<split>/<hash>-192-4-3-3-64-64/`.

## Scoring any run

```bash
python scripts/eval/evaluate_checkpoint.py --run-dir <run folder> \
    --split '${PS_DATA_ROOT}/pose96/LSP-132/combined132-96-Test.hdf5' \
    --out outputs/eval/lsp132.json --predictions outputs/eval/lsp132_preds.csv
```

`--run-dir` takes either a training folder or a downloaded release folder (`model.pth` + `config.json`). Add
`--trusted` to read a full training checkpoint (it is a pickle: only for files you produced). On the released
LSP-132 model this gives 81.28 / 86.91, the Table 2 cell (checked on CPU). `--legacy-pad-pooling 1` scores a
checkpoint of the earlier code version (unmasked padding; keep `--batch-size 64`), and `--seed` picks the random
50-frame crop of the graph models.

## Table 2: accuracy against baselines trained from scratch

| Row | Train | Notes |
|---|---|---|
| PocketSign | `bash scripts/train/table2_pocketsign.sh [corpus ...]` | seeds 380 / 379 / 381 / 382 for WLASL100 / MSASL100 / LSP-132 / LSA64, `--bucket_by_length=1` |
| SPOTER*, SiLT*, GCN-BERT*, Pose-TGCN* | `bash scripts/train/table2_baselines.sh [corpus ...]` | best seed per cell (in the script and `paper_runs.yaml`), no length grouping |

Score each run with `evaluate_checkpoint.py` on the test split; top-1 / top-5 are the two numbers of each cell.
The pretrained rows (Uni-Sign, SignBERT+, BEST, ...) are quoted from their papers.

## Table 3: PocketSign against Uni-Sign

1. PocketSign: the Table 2 runs of LSP-132 and LSA64, scored with `--predictions` to get per-clip results.
2. Uni-Sign: see `scripts/unisign/README.md`. `PROTOCOL=original` (Uni-Sign's 20-epoch recipe) and
   `PROTOCOL=ours` (2,000-epoch schedule stopped at 200, our checkpoint rule) give the two Uni-Sign rows;
   `scripts/unisign/checkpoint_rules.py` reads every rule from the run's log. The fine-tuned weights of
   three of the four Uni-Sign cells are released (CC BY-NC-SA 4.0 like every released weight, with attribution to Uni-Sign) in the model repo as
   `<corpus>/unisign_csl/<run>/model.pth` (`LSP-132/.../our_criterion_s42`,
   `LSP-132/.../original_protocol_20ep_s42`, `LSA64/.../original_protocol_20ep_s42`); score one without
   training with `bash scripts/unisign/eval.sh <model.pth> <out_dir>`. The LSA64 "our criterion" checkpoint
   (epoch 100 of 2,000) was not saved, so that cell is reproducible only from its log or by re-training.
3. Statistics (Wilson intervals, per-class accuracy, bootstrap of the paired difference, exact McNemar):

```bash
python scripts/eval/paired_stats.py --pocketsign outputs/eval/lsp132_preds.csv \
    --unisign-dir outputs/unisign/lsp132_s42/eval --unisign-labels '${PS_DATA_ROOT}/unisign/LSP-132/labels.test'
```

## Table 4: does the gate help? (ablation)

```bash
bash scripts/train/table4_gate_ablation.sh            # LSP-132 and LSA64, seed 379, 2,000 epochs
```

| Readout / gate | `--model_name` |
|---|---|
| mean-pooling, no gate | `encoder_only_pos` |
| mean-pooling, gate | `encoder_only_pos_attmap` |
| CLS token, no gate | `cls_only_pos` |
| CLS token, gate | `signert` (PocketSign) |

The WLASL100 and MSASL100 rows were produced by an earlier version of the code (MSASL100 with a 3.35M
configuration: 64 heads, 6 layers, feed-forward 1024). Their metrics and per-gloss CSVs are released (`legacy_*` runs)
together with their lowest-validation-loss weights (recovered from the authors' W&B model artifacts). Scored with
the earlier code's unmasked padding and the training batch size (`evaluate_checkpoint.py --legacy-pad-pooling 1
--batch-size 64`, what `reproduce_paper.py --table 4` does, and `evaluate_checkpoint.py`'s default for `legacy_*` folders), all 8 give the printed number exactly. The
`test_top1_rescored_original_code` in their `config.json` (and the manifest's `metric_top1`) was measured with a
smaller evaluation batch, which moves 4 of them by 1-9 test clips. The script can train those corpora with today's
recipe, which is not the same experiment.

Controls of Section 4.2.2 (WLASL100, same protocol):

```bash
bash scripts/train/controls_gate.sh                   # static gate (77.91) and no gate with FF 128 (75.19)
```

## Table 5: model size and speed

```bash
python scripts/eval/count_params.py                   # parameters (100-sign head)
python scripts/eval/latency_bench.py --out outputs/latency.json
```

Batch 1, 55 frames (50 for the graph models), 30 warm-up and 300 timed runs, median, CPU on one thread (and the
GPU with synchronisation, if present). Times depend on the machine; the ranking and the ratios are what carries
over. The browser timing used an ONNX export (`scripts/eval/export_onnx.py`; the released
`onnx/pocketsign_WLASL100.onnx` is the exact file that was timed, input `[1, 55, 192]`). Uni-Sign's time was
measured with its own inference code (pose encoder + mT5 decoding) and is not reproduced by this script.

## Table 6: variation over seeds

```bash
bash scripts/train/table6_seeds.sh                    # LSP-132, WLASL100, LSA64
```

PocketSign: seeds 379-381 (LSA64: 379-382); baselines: seeds 379-381. Mean and standard deviation of the
test top-1 of the runs listed under `table6` in `configs/paper_runs.yaml`. The LSA64 baseline seeds 380 / 381
were trained later with flip augmentation on and length grouping (`BASELINE_LSA64_X` in
`scripts/train/common.sh`); seed 379 with the common baseline recipe. All twelve LSA64 baseline runs are
released and give the paper's means exactly (Pose-TGCN* 98.85 +- 0.48, SPOTER* 95.62 +- 1.43, SiLT*
97.81 +- 1.36, GCN-BERT* 97.40 +- 0.48).

## Section 4.4, Figures 3 and 4: the gate and ASL-LEX handedness

The paper's interpretability analysis used one WLASL100 PocketSign checkpoint of the earlier code version (not a
Table 2 / Table 6 run). It is released as `WLASL100/pocketsign/interpretability_029b3184/` (test top-1 81.40):

```bash
python scripts/download_checkpoints.py --run interpretability_029b3184       # -> $PS_OUTPUT_ROOT/checkpoints/...
python scripts/data/select_96_from_135.py --corpus WLASL100 --download     # the 96-point WLASL100 splits
python scripts/eval/asllex_handedness.py \
    --run-dir '${PS_OUTPUT_ROOT}/checkpoints/WLASL100/pocketsign/interpretability_029b3184' --out outputs/asllex.json
```

The script records the gate of the 258 WLASL100 test clips (no augmentation), takes per clip the raw mean gate
weight of each region (body, left = non-dominant hand, right = dominant hand, face; each wrist with its hand),
averages it per sign, joins the ASL-LEX 2.0 labels (`configs/asllex_wlasl100_handedness.csv`) and fits the
logistic regressions. Output with the released checkpoint (CPU; identical gates to the authors' original
analysis code, max difference 0.0):

| Paper (Section 4.4 / Figures 3-4) | Paper | Script output |
|---|---|---|
| unambiguous signs (one- / two-handed) | 84 (43 / 41) | 84 (43 / 41) |
| 4-region model, non-dominant hand coefficient p | 0.005 | 0.0048 |
| 4-region model, other regions p | >= 0.14 | 0.141 (body), 0.628 (dominant hand), 0.154 (face) |
| LR test, 4 regions vs non-dominant hand alone (chi2, 3 df) | p = 0.06 | chi2 7.51, p = 0.057 |
| non-dominant-hand weight, one- / two-handed mean | 0.19 / 0.45 | 0.193 / 0.452 |
| AUC of the non-dominant-hand weight | 0.91 | 0.908 (bootstrap 95% CI 0.84-0.96) |
| leave-one-out accuracy, non-dominant hand alone vs majority class | 80% vs 51% | 79.8% vs 51.2% |
| Figure 3, CANDY / PAINT left-hand weight | 0.01 / 0.41 | share 0.006 / 0.407 (raw 0.011 / 0.729) |
| Figure 4a, per-SD coefficients (body, non-dom., dom., face) | plot | 0.51, 1.86 [0.57, 3.15], -0.29, -0.58 |

Two notes. The likelihood-ratio test of the paper compares the four-region model with the non-dominant hand
alone; the test against the intercept-only model (p = 3.5e-12) is a different statistic. Figure 3 labels CANDY and
PAINT (the signs with the lowest and highest left-hand value) with the left hand's *share* of the four region
means (per clip, then averaged over the sign's clips), while Section 4.4 and Figure 4 use the raw mean weight;
the script reports both. `--trusted` lets `--run-dir` point at the original training folder instead
(`checkpoint_best_model.pth` + `dict_labels_dataset.json`); it gives the same output.

Per clip, `PocketSignPredictor.predict(...)["gate_regions"]` (inference) or
`pocketsign.keypoints.gate_by_region(gate)` gives the raw mean gate weight of the four regions.
