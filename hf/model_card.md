---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: video-classification
tags:
- sign-language
- sign-language-recognition
- isolated-sign-language-recognition
- pose-estimation
- keypoints
- transformer
- interpretability
- low-resource
- onnx
datasets:
- CristianLazoQuispe/LSP-132-pose
metrics:
- accuracy
---

# PocketSign: checkpoints

Trained weights behind the numbers of **"PocketSign: A Lightweight and Interpretable Sign Language
Recognition for Low-Resource Languages"** (VISAPP 2027, under review).

| Resource | Link |
| --- | --- |
| Paper | coming soon |
| Code | https://github.com/CristianLazoQuispe/PocketSign |
| Project page | https://cristianlazoquispe.github.io/PocketSign/ |
| LSP-132 keypoints | https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose |
| Demo | https://huggingface.co/spaces/CristianLazoQuispe/PocketSign |

PocketSign is a 0.61M-parameter pose transformer for isolated sign language recognition, trained from
scratch on the target language. Its input is the sequence of 96 RTMPose whole-body keypoints of a clip
(42 face, 21 per hand, 12 upper body), flattened to `[T, 192]` and used directly as the model dimension
(no input embedding). A **keypoint gate** (mean over frames, then Linear(192, 192), ReLU, Linear,
sigmoid) gives one weight in [0, 1] per input coordinate of each clip and scales the input before the
encoder; sinusoidal positional encoding, a CLS token and three pre-norm encoder layers (4 heads,
feed-forward 64, dropout 0.3) follow, and a linear layer on the CLS output predicts the sign. Because
each gate weight belongs to a named keypoint, every prediction can be drawn back onto the body.

## Results (per-instance test accuracy, %)

Table 2 of the paper: the best run of each model trained from scratch in one shared pipeline (same
96-keypoint input, augmentation and checkpoint rule). `*`: reproduced by the authors.

| Model | WLASL100 top-1 / top-5 | MSASL100 | LSP-132 | LSA64 |
| --- | --- | --- | --- | --- |
| SPOTER* | 70.54 / 89.92 | 68.56 / 86.00 | 77.02 / 84.79 | 96.88 / 99.38 |
| SiLT* | 72.09 / 91.09 | 68.96 / 84.41 | 74.89 / 84.79 | 99.38 / 100.00 |
| GCN-BERT* | 74.42 / 91.47 | 66.45 / 83.88 | 71.49 / 85.11 | 97.81 / 99.38 |
| Pose-TGCN* | 78.29 / 90.70 | 68.96 / 86.00 | 80.32 / 85.64 | 99.38 / 100.00 |
| **PocketSign (0.61M)** | **79.46 / 94.96** | **77.94 / 91.02** | **81.28 / 86.91** | **99.69 / 100.00** |

Table 3: against Uni-Sign_CSL (587.75M, pretrained on Chinese Sign Language, fine-tuned per corpus).

| Corpus | Uni-Sign_CSL, our criterion | Uni-Sign_CSL, orig. protocol (20 epochs) | PocketSign |
| --- | --- | --- | --- |
| LSP-132 | 82.87 | 81.49 | 81.28 |
| LSA64 | 96.25 | 96.25 | 99.69 |

The fine-tuned Uni-Sign_CSL weights of three of these four cells are in `<corpus>/unisign_csl/<run>/model.pth`
(see "Uni-Sign_CSL weights" below); the LSA64 "our criterion" checkpoint was not saved.

Table 6 (mean ± sd over seeds): PocketSign 81.06 ± 0.28 on LSP-132 (3 seeds), 78.94 ± 0.89 on
WLASL100 (3 seeds), 98.75 ± 0.77 on LSA64 (4 seeds); every baseline mean of Table 6 is released seed by seed
(LSA64: seeds 379-381; seeds 380 / 381 were trained with flip augmentation on and length grouping, see their
`config.json`).

Section 4.4 and Figures 3-4 (the gate against ASL-LEX handedness) used an earlier-code-version WLASL100
checkpoint, released as `WLASL100/pocketsign/interpretability_029b3184/` (`model.pth`, `config.json`,
`dict_labels_dataset.json`; test top-1 81.40). `scripts/eval/asllex_handedness.py --run-dir <that folder>`
reproduces every number of the section (n = 84, p = 0.005 / LR test p = 0.06, 0.19 / 0.45, AUC 0.91, 80% vs 51%).

## Layout

```
<corpus>/<model>/<run>/model.pth            plain state_dict, loads with torch.load(..., weights_only=True)
<corpus>/<model>/<run>/final_metrics.json   test metrics of the selected checkpoint, as written by training
<corpus>/<model>/<run>/config.json          build_model arguments, recipe, checkpoint epoch, id2label, paper cells
onnx/pocketsign_WLASL100.onnx               PocketSign, WLASL100 seed 379 (the Table 5 latency model)
MANIFEST.csv                                one row per file: path, sha256, size, corpus, model, seed,
                                            paper_table, paper_cell, metric_top1, source_path
```

- `corpus`: `WLASL100`, `MSASL100`, `LSP-132`, `LSA64`.
- `model`: `pocketsign`, the reproduced baselines `spoter`, `silt`, `gcn_bert`, `pose_tgcn`, the Table 4
  gate-ablation variants `ablation_{meanpool,cls}_{nogate,gate}`, the Section 4.2.2 controls
  `control_static_gate` and `control_nogate_ffn128`, and `unisign_csl` (Table 3, Uni-Sign's own layout,
  derived from Uni-Sign's weights, see the licence below).
- `run`: the experiment name of the run in the authors' results (the seed is its `_s<seed>` suffix, 379
  when there is none), so every file can be traced back to its training log.
- `paper_table` / `paper_cell` in `MANIFEST.csv` say which printed number each run backs; a run can back
  several (for example the best seed of Table 2 is also one of the seeds of Table 6).

Only the checkpoint picked by the paper's selection rule is released for each run: the epoch with the
lowest 80-epoch moving average of validation loss; training stops when the 80-epoch moving average of
validation accuracy has not improved for 800 epochs (6,000-epoch budget; 2,000 for Table 4 and the
controls). Parameter names follow the original code: `importance_predictor` is the keypoint gate and
`linear_class` the classifier.

## Usage

```bash
pip install huggingface_hub torch
# With the code repository: download by table / corpus / model / seed (sha256-checked)
python scripts/download_checkpoints.py --table "Table 2" --model pocketsign
python scripts/download_checkpoints.py --corpus LSP-132 --model pocketsign --seed 381
python scripts/download_checkpoints.py --list --table "Table 6"
```

```python
import json, torch
from huggingface_hub import hf_hub_download

repo = "CristianLazoQuispe/PocketSign-models"
run = "LSP-132/pocketsign/fo_p132_pocket_s381"
state = torch.load(hf_hub_download(repo, f"{run}/model.pth"), map_location="cpu", weights_only=True)
config = json.load(open(hf_hub_download(repo, f"{run}/config.json")))
labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]

from pocketsign.models import build_model   # from the code repository (pip install -e .)
model = build_model(**config["build_model"]).eval()
model.load_state_dict(state, strict=True)
```

(`interpretability_029b3184` comes from the earlier code version, whose positional-encoding table holds 1,000
positions: pass `state` through `pocketsign.checkpoint.adapt_state_dict(model, state)` first.)

### Uni-Sign_CSL weights (Table 3)

| Folder | Paper cell | Epoch | Test top-1 |
| --- | --- | --- | --- |
| `LSP-132/unisign_csl/our_criterion_s42` | LSP-132, our criterion | 199 | 82.87 |
| `LSP-132/unisign_csl/original_protocol_20ep_s42` | LSP-132, orig. protocol | 19 | 81.49 |
| `LSA64/unisign_csl/original_protocol_20ep_s42` | LSA64, orig. protocol | 17 | 96.25 |
| `LSA64/unisign_csl/our_criterion_2000ep` | LSA64, our criterion | 100 | 96.25 (log only, no weights) |

Each `model.pth` (1.18 GB, bfloat16) is `{"model": state_dict}`, the layout Uni-Sign's `fine_tuning.py
--finetune` reads (`torch.load(path)["model"]`, `strict=True`); it also loads with
`torch.load(path, weights_only=True)`. They need Uni-Sign's code (not redistributed here): clone
https://github.com/ZechengLi19/Uni-Sign at `eed438b`, apply `scripts/unisign/unisign_pocketsign.patch` from
the code repository and run `bash scripts/unisign/eval.sh model.pth <out_dir>`. `config.json` gives the
source run, epoch, selection rule and licence; `train_log.jsonl` is the per-epoch log.

The input is a float tensor `[B, T, 192]`: the 96 keypoints in the order of `points_96.csv` (code
repository), each as (x, y) divided by the frame width and height, unreliable keypoints set to 0, and
the right hand treated as dominant. The ONNX file has a fixed input `x` of shape `[1, 55, 192]` and
output `logits` `[1, 100]` (the WLASL100 glosses in the order of that run's `config.json`).

## What is not here

- **Uni-Sign_CSL, LSA64 "our criterion".** The checkpoint of this cell (epoch 100 of a 2,000-epoch run)
  was not saved; its number comes from the run's per-epoch log. The other three Table 3 Uni-Sign cells
  have their weights here.
- **Table 4, WLASL100 and MSASL100 rows.** They were trained by an earlier version of the code (the
  MSASL100 sweep at 3.35M parameters, as the table caption says). Their numbers are re-derived from that
  record's per-gloss test counts at the lowest-validation-loss checkpoint, but the weight files saved with
  those runs are the lowest-validation-loss checkpoints, recovered from the authors' W&B model artifacts.
  Scored as that code version did (unmasked padding, test batch 64: `evaluate_checkpoint.py
  --legacy-pad-pooling 1 --batch-size 64`), all 8 reproduce the printed number exactly; `config.json`
  (`weights`) gives the W&B run and epoch (its `test_top1_rescored_original_code` used a smaller test batch).

## Training data

WLASL100, MSASL100 and LSA64 use the official splits and the RTMPose keypoints released with
WholeBodyPose (Lazo-Quispe et al., 2026). LSP-132 (Peruvian Sign Language, 5,927 clips of 132 signs: a
studio recording split by signer plus 931 clips cut from PUCP-305 and Aprendo en Casa) is released as
keypoints in [LSP-132-pose](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose).

## Intended use and limitations

Research on isolated sign recognition from pose for low-resource sign languages and on interpretable
gating. The models recognise only the 64-132 signs of their corpus, from clips of a single isolated sign;
they are not sign-language translators. The test sets of LSP-132 and LSA64 are small (940 and 320 clips),
so differences of a point or less should be read with care, and part of the LSP-132 test set (the clips
cut from continuous corpora) shares signers with training. The right hand is assumed dominant.

## Licence

All weights in this repository (every `model.pth`, the ONNX exports in `onnx/`, and the Uni-Sign_CSL
fine-tunes in `*/unisign_csl/*/model.pth`) are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): attribution, non-commercial (research)
use only. The Uni-Sign_CSL fine-tunes are derived from the released Uni-Sign_CSL weights (Li et al.,
"Uni-Sign: Toward Unified Sign Language Understanding at Scale", ICLR 2025,
https://huggingface.co/ZechengLi19/Uni-Sign), which are themselves CC BY-NC 4.0; please credit Uni-Sign
as well as this work when you use them (change: fine-tuned for isolated sign recognition on LSP-132 /
LSA64). The code is Apache 2.0, in the [GitHub repository](https://github.com/CristianLazoQuispe/PocketSign).
**Exception: every checkpoint trained on LSA64 (`LSA64/**`, including the LSA64 Uni-Sign_CSL fine-tune) is
released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**, because LSA64 is
ShareAlike; material derived from those checkpoints must keep that license.
The required attribution is citing this paper (BibTeX below) and the dataset each model was trained on.
**The terms of each original dataset also apply** (WLASL C-UDA, MS-ASL terms, LSA64 CC BY-NC-SA 4.0,
PUCP-305, Aprendo en Casa; see the dataset card of LSP-132-pose for the Peruvian data): where they are more
restrictive than CC BY-NC 4.0, they prevail. The weights are provided as is, without warranty or liability
(CC BY-NC 4.0, section 5). Keypoints were extracted with RTMPose / RTMW (Apache-2.0 code); those pose weights
were trained on non-commercial data (e.g. COCO-WholeBody, CC BY-NC 4.0), so commercial use of them is not
guaranteed either.

## Citation

```bibtex
@inproceedings{hanampa2027pocketsign,
  title     = {PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages},
  author    = {Hanampa Castillo, Viviana Selenia and Lazo Quispe, Cristian and Salazar-Espinosa, Mauricio and
               Martinez, Harvy and Bejarano, Gissella},
  booktitle = {Proceedings of the 22nd International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  note      = {Under review}
}
```
