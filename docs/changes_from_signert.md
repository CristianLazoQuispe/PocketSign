# What changed from the original SignERT code

PocketSign was developed in the lab's SignERT codebase (first commit 4 August 2026). **PocketSign is the model the
code calls `signert`** (`--model_name=signert`); the name was kept so that old checkpoints and scripts keep working.
This page lists what the PocketSign work changed in that code and how each change is switched. It is adapted from
`CHANGES_FROM_SIGNERT.md` of the paper's first code release by Viviana Selenia Hanampa Castillo (October 2026), with the flags and files
of this repository and the paper's current numbering (Section 4.2.2 = the gate controls).

All changes are switchable. With the defaults the architecture and the parameter count are those of the original
code: 595,776 + 193 x C parameters for C signs, i.e. 608,128 (LSA64, 64 signs), 615,076 (WLASL100 / MSASL100, 100
signs) and 621,252 (LSP-132, 132 signs) (`scripts/eval/count_params.py`). The only change on by default is the
padding fix (1); `--legacy_pad_pooling=1` turns it off.

| # | Change | Where (this repo) | Flag | Default | Used in the paper |
|---|---|---|---|---|---|
| 1 | Gate and mean-pooling ignore padded frames | `pocketsign/models/layers.py` (`masked_mean`), `models/pocketsign.py`, `models/ablations.py` | `--legacy_pad_pooling` | 0 (fix on) | every run |
| 2 | All-padding clips no longer produce NaN | `pocketsign/data/loader.py` (`collate_fn`) | none | always on | yes |
| 3 | Length bucketing of training batches | `pocketsign/data/sampler.py` | `--bucket_by_length`, `--bucket_pool_batches` | 0 (off) | PocketSign runs (`=1`); baselines off, except the LSA64 baseline seeds 380 / 381 |
| 4 | The region-drop switch really removes region drop | `pocketsign/data/augmentations/`, `data/dataset.py` | `--use_region_drop` | 1 | ablation only |
| 5 | Flip-only ablation keeps the other augmentations' rates | `pocketsign/data/augmentations/`, `data/dataset.py` | `--use_flip` | 1 | ablation only |
| 6 | Shared-vector ("static") gate control | `pocketsign/models/pocketsign.py` | `--gate_mode` | `mlp` (the paper's gate) | Section 4.2.2 control |
| 7 | Selectable keypoint set | `pocketsign/data/dataset.py`, spatial augmentations | `--landmarks_ref`, `--connections_ref` | the 96-keypoint files | no (96 keypoints everywhere) |
| 8 | Results saved without W&B | `pocketsign/training/trainer.py` (`final_metrics.json`) | none | always on | yes |

The original code also had a temporal-direction metric (`permutate_metrics`, extended to threshold 0.1 in the paper's
code); it is not used in the paper and is not part of this repository.

## 1. Padding fix

**Before:** the clips of a batch are zero-padded to the longest clip. The keypoint gate reads the clip's *average
pose*, and the mean-pooling models average the encoder outputs, both over the padded length. Padding is not neutral:
the dataset subtracts 0.5 from every coordinate first, so a padded frame looks like a pose at the body centre. The
same clip therefore got different gate values and predictions depending on which clips shared its batch: up to 0.43
drift in gate values and 1.87 points of top-1 spread from batch order alone.

**Now:** `masked_mean()` averages only the real frames, using the `padding_mask` the encoder already receives. The
gate is identical whatever the padded length, and the batch-order spread is 0.00 on all Table 6 checkpoints. No new
parameters. A model trained before the fix should be evaluated with `--legacy_pad_pooling=1` (the Table 4
WLASL100 / MSASL100 `legacy_*` runs; see `docs/reproduce.md`). The ASL-LEX checkpoint of Section 4.4
(`interpretability_029b3184`) is also from the earlier code version; the paper's analysis measured its gate with the
fix on, as `scripts/eval/asllex_handedness.py` does.

## 2. All-padding clips

A clip where pose detection failed on every frame is all zeros, so the padding mask covered every position.
Attention then took a softmax over a row of `-inf` and the NaN spread through the batch, silently stopping training
of the mean-pooling variants. `collate` now keeps the first position of such a clip valid. This changes nothing on
WLASL, MSASL or LSA64 (they have no such clip); it matters for the Peruvian data.

## 3. Length bucketing

The length-bucket batch sampler groups clips of similar length so that one long clip does not stretch a whole batch.
Padding drops from 68% to 16% (LSP-132), 53% to 5% (WLASL100) and 48% to 2% (LSA64), so training is faster. It stays
random: the epoch is shuffled, sorted only inside pools of 50 batches (`--bucket_pool_batches`), and the batches are
emitted in random order. It changes speed and batch composition, not correctness (that comes from change 1). The
paper's PocketSign runs use `--bucket_by_length=1`; the retrained baselines do not, except the LSA64 baseline seeds
380 / 381, which were run later with `--bucket_by_length=1 --is_right_dominant=0` (`BASELINE_LSA64_X` in
`scripts/train/common.sh`).

## 4. Region-drop switch

**Before:** `--use_region_drop=0` removed the explicit region-drop step, but region drop was also one of the random
spatial transforms, so it still fired on about 25% of the samples and erased the left hand five times more often
than the right. **Now** the flag removes it from both places. The spatial transforms are kept in a contiguous list so
that a missing one cannot silently turn a random draw into a no-op.

## 5. Flip-only ablation

`--use_flip=0` removes the horizontal flip but puts an identity transform in its slot, so every other spatial
transform is drawn exactly as often as with flip on. Ignored when `--is_right_dominant=1`, which already disables flip
and is what the paper's runs use (the exception is noted in 3).

## 6. Static gate (control)

`--gate_mode=static` replaces the per-clip gate with one learned vector shared by all clips (as in SiLT). This is the
control of Section 4.2.2: it keeps only 3.49 of the gate's 9.30 points on WLASL100.

## 7. Selectable keypoint set

`--landmarks_ref` and `--connections_ref` choose the keypoint CSVs, so the pipeline can read another front end (for
example COCO-WholeBody-133) without touching the model (`hidden_dim` must be 2 x the number of keypoints). The
arm-rotation augmentation builds its joint chain only from joints the keypoint set has, and switches itself off if a
chain is too short. With the 96-keypoint files nothing changes.

## 8. `final_metrics.json`

Training writes the final metrics of every run to `final_metrics.json` in the run folder, so results do not depend on
W&B. The paper's numbers are read from it: test top-1 / top-5 at the paper's checkpoint rule (minimum 80-epoch moving
average of validation loss; the rule was already in the original code). Runs of the paper's original code name these
keys `test_loss_acc` / `test_loss_top5_acc`; this repository writes them as `test_loss_Per-Inst Top-1` /
`test_loss_Per-Inst Top-5` (the original code wrote both).

## Other notes

- `--init_from` (initialise from another corpus's checkpoint) was added for an in-language pretraining test; it is
  not used in the paper.
- Uni-Sign (Table 3) is patched, not copied: `scripts/unisign/unisign_pocketsign.patch` applies to Uni-Sign commit `eed438b`.
  `POCKETSIGN_STOP_EPOCH=N` trains only the first N epochs of a longer schedule while the learning rate still follows
  the full schedule (the paper scores the first 200 epochs of a 2,000-epoch schedule), and `rule_checkpoint.pth` is
  the checkpoint at our rule. The "orig. protocol" rows use Uni-Sign unchanged in behaviour: 20 epochs, cosine
  schedule, its own best-validation-accuracy checkpoint. Each Uni-Sign checkpoint is about 1.2 GB.
- Environment of the paper's runs: Python 3.9, PyTorch 2.2.1 (CUDA 12.1), h5py 3.11.0, numpy 1.26.4, one NVIDIA A100
  per run; Uni-Sign ran in its own environment from its repository's `requirements.txt`.
