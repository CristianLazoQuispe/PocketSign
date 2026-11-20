# Reproducing the paper

Every number of the paper comes from a training run whose name, seed and result are listed in
`configs/paper_runs.yaml`. The released weights (`CristianLazoQuispe/PocketSign-models`, folder
`<corpus>/<model>/<run>/`) keep that run name. Below, for each table: the command that trains it and the command
that scores it.

Before you start: [installation.md](installation.md), then put the data in place ([data.md](data.md)).
Commands are run from the repository root; set `DRY_RUN=1` to print a training script's commands without
running them, and `PYTHON=` to choose the interpreter.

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
LSP-132 model this gives 81.28 / 86.91, the Table 2 cell (checked on CPU).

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
   `scripts/unisign/checkpoint_rules.py` reads every rule from the run's log.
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
configuration: 64 heads, 6 layers, feed-forward 1024). Their metrics are released (`legacy_*` runs), but their
weights do not reproduce the numbers with this code; the script can train those corpora with today's recipe,
which is not the same experiment.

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
test top-1 of the runs listed under `table6` in `configs/paper_runs.yaml`.

## Figure 4 / Section 4.2.3: the gate and ASL-LEX handedness

```bash
python scripts/eval/asllex_handedness.py --run-dir <WLASL100 run> \
    --split '${PS_DATA_ROOT}/pose96/WLASL100/WLASL100_96-Test.hdf5' --out outputs/asllex.json
```

It records the gate of every WLASL100 test clip, averages it per region and per sign, joins the ASL-LEX
handedness labels (`configs/asllex_wlasl100_handedness.csv`, 84 unambiguous signs) and fits the logistic
regression. The paper's figure was made with a WLASL100 checkpoint of the earlier code version, not with the
Table 2 run, so expect close but not identical statistics.

## Region view of the gate (Figure 3)

`PocketSignPredictor.predict(...)["gate_regions"]` (inference) or `pocketsign.keypoints.gate_by_region(gate)`
gives the mean gate weight of the body, left hand, right hand and face for a clip.
