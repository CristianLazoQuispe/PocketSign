"""Stage, upload and verify the paper's checkpoints in the Hugging Face model repo.

The inventory below (``RUNS``, ``METRICS_ONLY``, ``INTERPRETABILITY``, ``UNISIGN``, ``ONNX``) says which
training run backs which cell of the PocketSign paper (VISAPP 2027 #310): Tables 2, 3, 4 and 6, the two gate
controls of Section 4.2.2 and the interpretability analysis (Section 4.4, Figures 3-4). ``notes/PAPER_CHECKPOINT_MAP.md`` in the release workspace documents how every run was
matched to its number. Repo layout::

    <corpus>/<model>/<run>/model.pth            plain state_dict (torch.load(..., weights_only=True));
                                                unisign_csl: {"model": state_dict}, Uni-Sign's layout
    <corpus>/<model>/<run>/final_metrics.json   test metrics of the selected checkpoint (training output)
    <corpus>/<model>/<run>/config.json          architecture, recipe, selection rule, labels, paper cells
    onnx/pocketsign_<corpus>.onnx
    MANIFEST.csv                                path,sha256,size,corpus,model,seed,paper_table,paper_cell,
                                                metric_top1,source_path
    README.md                                   the model card (hf/model_card.md); all weights cc-by-nc-4.0

``corpus`` is one of WLASL100, MSASL100, LSP-132, LSA64 and ``<run>`` is the run's experiment name in the
authors' original results. Only the checkpoint the paper's selection rule picked is released (lowest
80-epoch moving average of validation loss, ``checkpoint_best_loss_model_meanw.pth``), never the
last-epoch file. The training checkpoint pickles optimiser state and objects of the original code
(``Src.signert...``), so ``--build`` stores its ``model_state_dict`` alone as ``model.pth`` (needs
torch); every other file is a symlink into the results, except JSON files that contained absolute
paths, which are written as cleaned copies.

Source trees are given as ``--root NAME=DIR`` (or ``$PS_SRC_<NAME>``):

    fc        the main code base's ``Results/checkpoints``          (finalcode_Results/checkpoints)
    ps        the Pocket-sign extension's ``Results/checkpoints``  (pocketsign_Results/checkpoints)
    legacy    the earlier SignERT record ``Results/checkpoints``    (CSVs + archived Table 4 / Fig 3-4 weights)
    unisign   the Pocket-sign extension's ``Results`` (Uni-Sign logs and the three saved Table 3 checkpoints)
    onnx      the folder with the browser-benchmark ONNX exports
    x18       the LSA64 baseline seeds 380 / 381 checkout's ``Results/checkpoints`` (lsa64_extra_seeds)
    wandb     folder with ``<wandb_id>/checkpoint_best_loss_model_meanw.pth`` downloaded from the W&B artifacts
              of the eight Table 4 WLASL100 / MSASL100 runs

The HF token comes from ``$HF_TOKEN`` / ``$HUGGINGFACE_TOKEN`` or from ``HUGGINGFACE_TOKEN`` in
``--env-file`` (read with python-dotenv). It is never printed. The repo is always created private, and
nothing is written to a repo that is public.

    python hf/upload_checkpoints.py --dry-run --root fc=... --root ps=... --root legacy=... ...
    python hf/upload_checkpoints.py --build --root fc=... ... --staging hf_staging/models
    python hf/upload_checkpoints.py --upload --staging hf_staging/models
    python hf/upload_checkpoints.py --verify --staging hf_staging/models
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO_ID = "CristianLazoQuispe/PocketSign-models"
MANIFEST_COLS = [
    "path",
    "sha256",
    "size",
    "corpus",
    "model",
    "seed",
    "paper_table",
    "paper_cell",
    "metric_top1",
    "source_path",
]
EXTRA_FILES = ("README.md", "MANIFEST.csv", ".gitattributes")
ROOT_LABELS = {
    "fc": "finalcode_Results/checkpoints",
    "ps": "pocketsign_Results/checkpoints",
    "legacy": "signert_legacy_Results/checkpoints",
    "unisign": "pocketsign_Results",
    "onnx": "wasmbench/models",
    "x18": "lsa64_extra_seeds/Results/checkpoints",
    "wandb": "wandb:sign-language-processing/improvingISLR (model artifacts best-test_loss_model_<run>.pth:v4)",
}
SELECTED = "checkpoint_best_loss_model_meanw.pth"
SELECTION_RULE = (
    "checkpoint with the lowest 80-epoch moving average of validation loss "
    "(training stops when the 80-epoch moving average of validation accuracy has not improved for 800 epochs)"
)
PAPER = "PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages"

# The shared training recipe (Appendix A of the paper); per-run differences are in Run.args.
RECIPE = {
    "optimizer": "adamw",
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "lr_schedule": "cosine to 1e-6 over the epoch budget",
    "batch_size": 64,
    "label_smoothing": 0.2,
    "loss": "class-weighted cross-entropy (weights from validation counts)",
    "train_augmentation": 1,
    "n_spatial_aug": 3,
    "n_temporal_aug": 3,
    "use_mixup": 1,
    "early_stopping_patience": 800,
    "dropout": 0.3,
    "norm_first": 1,
}
# code model_name -> (paper name, what it is)
ARCHS = {
    "signert": ("PocketSign", "keypoint gate + sinusoidal PE + CLS-token readout (the paper's model)"),
    "cls_only_pos": ("PocketSign without gate", "sinusoidal PE + CLS-token readout, no keypoint gate"),
    "encoder_only_pos": ("Mean-pooling encoder", "sinusoidal PE + mean-pooling readout, no keypoint gate"),
    "encoder_only_pos_attmap": ("Mean-pooling encoder + gate", "keypoint gate + sinusoidal PE + mean-pooling readout"),
    "spoter": ("SPOTER*", "reproduced baseline (Bohacek and Hruz, 2022)"),
    "silt": ("SiLT*", "reproduced baseline (Luna-Jimenez et al., 2023)"),
    "gcn_bert": ("GCN-BERT*", "reproduced baseline (Tunga et al., 2021)"),
    "pose_tgcn": ("Pose-TGCN*", "reproduced baseline (Li et al., 2020)"),
}
DATA_FILES = {
    "WLASL100": "WLASL100_96-{Train,Val,Test}.hdf5",
    "MSASL100": "MSASL100_96-{Train,Val,Test}.hdf5",
    "LSA64": "LSA64_96-{Train,Val,Test}.hdf5",
    "LSP-132": "combined132-96-{Train,Val,Test}.hdf5 (dataset CristianLazoQuispe/LSP-132-pose)",
}


@dataclass
class Run:
    """One released checkpoint."""

    corpus: str
    model: str  # folder slug in the repo
    run: str  # experiment name in the original results
    root: str  # fc | ps
    arch: str  # code model_name
    seed: int
    cells: List[Tuple[str, str, str]] = field(default_factory=list)  # (table, cell, printed value)
    args: Dict = field(default_factory=dict)  # per-run training arguments that differ from RECIPE
    note: str = ""

    @property
    def prefix(self) -> str:
        return f"{self.corpus}/{self.model}/{self.run}"

    @property
    def paper_table(self) -> str:
        seen = []
        for t, _, _ in self.cells:
            if t not in seen:
                seen.append(t)
        return "; ".join(seen)

    @property
    def paper_cell(self) -> str:
        return "; ".join(f"{t}: {c} = {v}" for t, c, v in self.cells)


def _t2(corpus, name, top1, top5):
    return ("Table 2", f"{corpus} {name} top-1 / top-5", f"{top1} / {top5}")


def _t6(corpus, name, value, seeds):
    return ("Table 6", f"{corpus} {name} mean +- sd over seeds {seeds}", value)


def _inventory() -> List[Run]:
    R: List[Run] = []
    pocket6 = {"epochs": 6000, "bucket_by_length": 1, "is_right_dominant": 1}
    base6 = {"epochs": 6000, "is_right_dominant": 1}

    # ---- WLASL100 (main code base) ---------------------------------------------------------------
    t6 = lambda name, v: _t6("WLASL100", name, v, "379/380/381")  # noqa: E731
    R += [
        Run("WLASL100", "pocketsign", "v2_wlasl100_bucket", "fc", "signert", 379,
            [t6("PocketSign", "78.94 +- 0.89"), ("Table 5", "latency model (100-sign head)", "-")], pocket6,
            "Seed 379. Also the model timed in Table 5 and exported to onnx/pocketsign_WLASL100.onnx."),
        Run("WLASL100", "pocketsign", "v2_wlasl100_bucket_s380", "fc", "signert", 380,
            [_t2("WLASL100", "PocketSign", "79.46", "94.96"), t6("PocketSign", "78.94 +- 0.89")], pocket6),
        Run("WLASL100", "pocketsign", "v2_wlasl100_bucket_s381", "fc", "signert", 381,
            [t6("PocketSign", "78.94 +- 0.89")], pocket6),
        Run("WLASL100", "pose_tgcn", "b_wlasl100_pose_tgcn", "fc", "pose_tgcn", 379,
            [t6("Pose-TGCN*", "77.13 +- 1.40")], base6),
        Run("WLASL100", "pose_tgcn", "b_wlasl100_pose_tgcn_s380", "fc", "pose_tgcn", 380,
            [_t2("WLASL100", "Pose-TGCN*", "78.29", "90.70"), t6("Pose-TGCN*", "77.13 +- 1.40")], base6),
        Run("WLASL100", "pose_tgcn", "b_wlasl100_pose_tgcn_s381", "fc", "pose_tgcn", 381,
            [t6("Pose-TGCN*", "77.13 +- 1.40")], base6),
        Run("WLASL100", "spoter", "v5_wlasl100_spoter", "fc", "spoter", 379,
            [_t2("WLASL100", "SPOTER*", "70.54", "89.92"), t6("SPOTER*", "68.99 +- 1.78")], base6),
        Run("WLASL100", "spoter", "b_wlasl100_spoter_s380", "fc", "spoter", 380, [t6("SPOTER*", "68.99 +- 1.78")], base6),
        Run("WLASL100", "spoter", "b_wlasl100_spoter_s381", "fc", "spoter", 381, [t6("SPOTER*", "68.99 +- 1.78")], base6),
        Run("WLASL100", "silt", "b_wlasl100_silt", "fc", "silt", 379,
            [_t2("WLASL100", "SiLT*", "72.09", "91.09"), t6("SiLT*", "70.28 +- 1.95")], base6),
        Run("WLASL100", "silt", "b_wlasl100_silt_s380", "fc", "silt", 380, [t6("SiLT*", "70.28 +- 1.95")], base6),
        Run("WLASL100", "silt", "b_wlasl100_silt_s381", "fc", "silt", 381, [t6("SiLT*", "70.28 +- 1.95")], base6),
        Run("WLASL100", "gcn_bert", "v5_wlasl100_gcn_bert", "fc", "gcn_bert", 379,
            [t6("GCN-BERT*", "70.28 +- 5.28")], base6),
        Run("WLASL100", "gcn_bert", "b_wlasl100_gcn_bert_s380", "fc", "gcn_bert", 380,
            [t6("GCN-BERT*", "70.28 +- 5.28")], base6),
        Run("WLASL100", "gcn_bert", "b_wlasl100_gcn_bert_s381", "fc", "gcn_bert", 381,
            [_t2("WLASL100", "GCN-BERT*", "74.42", "91.47"), t6("GCN-BERT*", "70.28 +- 5.28")], base6),
        # Section 4.2.2 controls (2,000-epoch protocol)
        Run("WLASL100", "control_static_gate", "v5_ctl_wlasl100_staticgate", "fc", "signert", 379,
            [("Section 4.2.2", "WLASL100 static (corpus-level) gate control, top-1", "77.91 (+3.49 over 74.42)")],
            {"epochs": 2000, "is_right_dominant": 1, "gate_mode": "static"},
            "One learned gate vector shared by every clip (SiLT-style)."),
        Run("WLASL100", "control_nogate_ffn128", "v5_ctl_wlasl100_nogate_ffn128", "fc", "cls_only_pos", 379,
            [("Section 4.2.2", "WLASL100 no gate, FF width 128 control, top-1", "75.19 (8.5 points behind 83.72)")],
            {"epochs": 2000, "is_right_dominant": 1, "dim_feedforward_encoder": 128},
            "The gate's parameters given to the feed-forward layers instead."),
    ]
    # ---- MSASL100 ----------------------------------------------------------------------------------
    R += [
        Run("MSASL100", "pocketsign", "v2_msasl100_bucket", "fc", "signert", 379,
            [_t2("MSASL100", "PocketSign", "77.94", "91.02")], pocket6),
        Run("MSASL100", "spoter", "b_msasl100_spoter", "fc", "spoter", 379,
            [_t2("MSASL100", "SPOTER*", "68.56", "86.00")], base6),
        Run("MSASL100", "silt", "b_msasl100_silt", "fc", "silt", 379, [_t2("MSASL100", "SiLT*", "68.96", "84.41")], base6),
        Run("MSASL100", "gcn_bert", "b_msasl100_gcn_bert", "fc", "gcn_bert", 379,
            [_t2("MSASL100", "GCN-BERT*", "66.45", "83.88")], base6),
        Run("MSASL100", "pose_tgcn", "b_msasl100_pose_tgcn", "fc", "pose_tgcn", 379,
            [_t2("MSASL100", "Pose-TGCN*", "68.96", "86.00")], base6),
    ]
    # ---- LSP-132 -------------------------------------------------------------------------------------
    t6 = lambda name, v: _t6("LSP-132", name, v, "379/380/381")  # noqa: E731
    for s in (379, 380, 381):
        cells = [t6("PocketSign", "81.06 +- 0.28")]
        if s == 381:
            cells = [_t2("LSP-132", "PocketSign", "81.28", "86.91"),
                     ("Table 3", "LSP-132 PocketSign (both Uni-Sign rows)", "81.28")] + cells
        R.append(Run("LSP-132", "pocketsign", f"fo_p132_pocket_s{s}", "ps", "signert", s, cells, pocket6))
    t2_lsp = {
        "spoter": (380, "SPOTER*", "77.02", "84.79", "75.04 +- 2.28"),
        "silt": (380, "SiLT*", "74.89", "84.79", "74.33 +- 0.53"),
        "gcn_bert": (380, "GCN-BERT*", "71.49", "85.11", "70.18 +- 1.20"),
        "pose_tgcn": (381, "Pose-TGCN*", "80.32", "85.64", "78.76 +- 1.60"),
    }
    for m, (best, name, top1, top5, mean) in t2_lsp.items():
        for s in (379, 380, 381):
            cells = ([_t2("LSP-132", name, top1, top5)] if s == best else []) + [t6(name, mean)]
            R.append(Run("LSP-132", m, f"fo_p132_base_{m}_s{s}", "fc", m, s, cells, base6))
    # ---- LSA64 ---------------------------------------------------------------------------------------
    for s in (379, 380, 381, 382):
        cells = [_t6("LSA64", "PocketSign", "98.75 +- 0.77", "379/380/381/382")]
        if s == 382:
            cells = [_t2("LSA64", "PocketSign", "99.69", "100.00"),
                     ("Table 3", "LSA64 PocketSign (both Uni-Sign rows)", "99.69")] + cells
        R.append(Run("LSA64", "pocketsign", f"fo_lsa64_pocket_s{s}", "ps", "signert", s, cells, pocket6))
    # Baselines: seed 379 in the main code base (flip off); seeds 380 / 381 were run later in a separate
    # checkout (root x18, `run_lsa64.sh`: same recipe but --is_right_dominant 0, i.e. flip on, and length bucketing).
    t2_lsa = {"spoter": (379, "SPOTER*", "96.88", "99.38", "95.62 +- 1.43"),
              "silt": (379, "SiLT*", "99.38", "100.00", "97.81 +- 1.36"),
              "pose_tgcn": (379, "Pose-TGCN*", "99.38", "100.00", "98.85 +- 0.48"),
              "gcn_bert": (381, "GCN-BERT*", "97.81", "99.38", "97.40 +- 0.48")}
    x18 = {"epochs": 6000, "is_right_dominant": 0, "bucket_by_length": 1}
    for m, (best, name, top1, top5, mean) in t2_lsa.items():
        for s in (379, 380, 381):
            cells = ([_t2("LSA64", name, top1, top5)] if s == best else []) + [_t6("LSA64", name, mean, "379/380/381")]
            if s == 379:
                R.append(Run("LSA64", m, f"fo_lsa64_base_{m}_s379", "fc", m, s, cells, base6))
            else:
                R.append(Run("LSA64", m, f"lsa64_base_{m}_s{s}", "x18", m, s, cells, x18,
                             "Seeds 380/381 of the LSA64 baselines were trained in a separate checkout of the same "
                             "code, with flip augmentation on (--is_right_dominant 0) and length bucketing."))
    # ---- Table 4 (gate ablation, 2,000-epoch protocol, seed 379) ---------------------------------------
    t4 = {
        "ablation_meanpool_nogate": ("encoder_only_pos", "mean-pooling readout, no gate"),
        "ablation_meanpool_gate": ("encoder_only_pos_attmap", "mean-pooling readout, gate"),
        "ablation_cls_nogate": ("cls_only_pos", "CLS-token readout, no gate"),
        "ablation_cls_gate": ("signert", "CLS-token readout, gate"),
    }
    vals = {
        "LSP-132": ("fo_p132_t6", {"ablation_meanpool_nogate": "75.53", "ablation_meanpool_gate": "79.47",
                                   "ablation_cls_nogate": "80.53", "ablation_cls_gate": "80.74"}),
        "LSA64": ("fo_lsa64_t6", {"ablation_meanpool_nogate": "98.75", "ablation_meanpool_gate": "99.38",
                                  "ablation_cls_nogate": "100.00", "ablation_cls_gate": "100.00"}),
    }
    suffix = {"ablation_meanpool_nogate": "meanpool", "ablation_meanpool_gate": "meanpool_gate",
              "ablation_cls_nogate": "cls", "ablation_cls_gate": "cls_gate"}
    for corpus, (pre, v) in vals.items():
        for m, (arch, what) in t4.items():
            R.append(Run(corpus, m, f"{pre}_{suffix[m]}", "fc", arch, 379,
                         [("Table 4", f"{corpus} {what}, top-1", v[m])],
                         {"epochs": 2000, "is_right_dominant": 1}))
    return R


# Table 4 cells of WLASL100 / MSASL100: produced by an earlier code version (the CVPR SignERT record).
# Their numbers are the per-gloss CSV of each run at its lowest-validation-loss checkpoint. That checkpoint
# (checkpoint_best_loss_model_meanw.pth) was deleted from disk but survives as the W&B model artifact
# best-test_loss_model_<wandb_id>.pth:v4 (final version, end of training); --root wandb=<dir with
# <wandb_id>/checkpoint_best_loss_model_meanw.pth> releases it. Without it, the best-val-accuracy file saved
# next to the CSV (checkpoint_best_model.pth) is released as an archive instead.
METRICS_ONLY = [
    ("WLASL100", "ablation_meanpool_nogate", "legacy_13bfb873", "aug_spatial3+temporal3+mixup/WLASL100_96-Train/13bfb873-192-4-3-3-64-64", "encoder_only_pos", "73.26"),
    ("WLASL100", "ablation_meanpool_gate", "legacy_e5928936", "aug_spatial3+temporal3+mixup/WLASL100_96-Train/e5928936-192-4-3-3-64-64", "encoder_only_pos_attmap", "80.23"),
    ("WLASL100", "ablation_cls_nogate", "legacy_75928b0a", "aug_spatial3+temporal3+mixup/WLASL100_96-Train/75928b0a-192-4-3-3-64-64", "cls_only_pos", "74.42"),
    ("WLASL100", "ablation_cls_gate", "legacy_707b2795", "aug_spatial3+temporal3+mixup/WLASL100_96-Train/707b2795-192-4-3-3-64-64", "signert", "83.72"),
    ("MSASL100", "ablation_meanpool_nogate", "legacy_a0673b25", "aug_spatial3+temporal3+mixup/MSASL100_96-Train/a0673b25-192-64-6-3-1024-64", "encoder_only_pos", "78.47"),
    ("MSASL100", "ablation_meanpool_gate", "legacy_25e9eb41", "aug_spatial3+temporal3+mixup/MSASL100_96-Train/25e9eb41-192-64-6-3-1024-64", "encoder_only_pos_attmap", "82.56"),
    ("MSASL100", "ablation_cls_nogate", "legacy_77aaa66a", "aug_spatial3+temporal3+mixup/MSASL100_96-Train/77aaa66a-192-64-6-3-1024-64", "cls_only_pos", "81.77"),
    ("MSASL100", "ablation_cls_gate", "legacy_5202e7a9", "aug_spatial3+temporal3+mixup/MSASL100_96-Train/5202e7a9-192-64-6-3-1024-64", "signert", "84.94"),
]
# run -> (W&B run id, checkpoint epoch, top-1 re-scored with the original code and its unmasked padding,
#         glosses whose test counts differ from the CSV). Exact for 4/8; the rest differ by 1-9 clips, most
#         likely because the original unmasked padding makes the result depend on the evaluation batching.
WANDB_T4 = {
    # (W&B run, epoch, test top-1 with legacy_pad_pooling=1 at test batch 64 = the printed number, top-1 at batch 16)
    "legacy_13bfb873": ("mry0f1p0", 2000, 73.26, 72.87), "legacy_e5928936": ("81gmanvh", 1890, 80.23, 79.84),
    "legacy_75928b0a": ("uqqe0nfn", 2000, 74.42, 74.42), "legacy_707b2795": ("i1marm1h", 1757, 83.72, 83.72),
    "legacy_a0673b25": ("y5qr4qsp", 1948, 78.47, 77.81), "legacy_25e9eb41": ("304tr2dt", 1832, 82.56, 82.56),
    "legacy_77aaa66a": ("fkf03p4i", 2000, 81.77, 81.77), "legacy_5202e7a9": ("w17fdwrn", 1867, 84.94, 84.81),
}
LEGACY_EVAL = {  # top-1 of the saved checkpoint_best_model.pth re-scored with the original code (mask / legacy padding)
    "legacy_13bfb873": (64.73, 73.26), "legacy_e5928936": (74.42, 75.97), "legacy_75928b0a": (74.03, 74.03),
    "legacy_707b2795": (81.78, 82.95), "legacy_a0673b25": (77.28, 78.20), "legacy_25e9eb41": (80.18, 80.05),
    "legacy_77aaa66a": (82.30, 82.30), "legacy_5202e7a9": (84.41, 84.02),
}

# Section 4.4 / Figures 3-4 (gate vs ASL-LEX handedness): the WLASL100 PocketSign checkpoint of the earlier code
# version that the paper's interpretability figures read (paper sources: figures/make_handedness_logit.py,
# make_skeleton_regions.py). Saved as checkpoint_best_model.pth only; re-scored with the released code it gives
# 81.40 top-1 (210/258), the test_loss row of its df_merged_best_test_loss.csv, and its gates reproduce every
# number of Section 4.4 (scripts/eval/asllex_handedness.py).
INTERPRETABILITY = [
    dict(corpus="WLASL100", model="pocketsign", run="interpretability_029b3184", root="legacy",
         rel="FinalOriginal+Flip:aug_spatial3+aug_temporal3+mixup/WLASL100_96-Train/029b3184-192-4-3-3-64-64",
         ckpt="checkpoint_best_model.pth", top1=81.40, paper_table="Fig3-4, Sec4.4",
         paper_cell="Fig3-4, Sec4.4: gate vs ASL-LEX handedness (84 WLASL100 signs; non-dominant hand p = 0.005, "
         "LR test p = 0.06, means 0.19 / 0.45, AUC 0.91, LOO 80% vs 51%; CANDY / PAINT 0.01 / 0.41)"),
]

# Uni-Sign_CSL fine-tuned on LSP-132 / LSA64 (Table 3). The three saved checkpoints (1.18 GB each, bfloat16) are
# released as <corpus>/unisign_csl/<run>/model.pth in Uni-Sign's own layout ({"model": state_dict}, the key its
# fine_tuning.py --finetune reads), with their metrics and per-epoch logs. ``ckpt`` is relative to --root unisign.
# The LSA64 "our criterion" checkpoint (epoch 100 of a 2,000-epoch run) was never saved: only its log exists.
# Licence: every released weight is cc-by-nc-4.0; these fine-tunes also derive from Uni-Sign_CSL's CC BY-NC 4.0
# weights, so their config.json carries the attribution (UNISIGN_LICENSE).
UNISIGN = [
    dict(corpus="LSP-132", run="our_criterion_s42", table_cell="LSP-132 Uni-Sign_CSL, our criterion", value="82.87",
         top1=82.87, top1_per_class=80.90, epoch=199, epochs_scored=200, schedule_epochs=2000, seed=42,
         rule="lowest 80-epoch moving average of dev loss among the first 200 epochs of a 2,000-epoch cosine schedule",
         evaluated="re-evaluation of the saved rule checkpoint (779/940); the per-epoch log gives the same 82.87",
         log="unisign_seeds/pucp132_s42/log.txt",
         ckpt="unisign_seeds/pucp132_s42/rule_checkpoint.pth",
         saved_checkpoint="unisign_seeds/pucp132_s42/rule_checkpoint.pth (released as model.pth)"),
    dict(corpus="LSP-132", run="original_protocol_20ep_s42", table_cell="LSP-132 Uni-Sign_CSL, orig. protocol",
         value="81.49", top1=81.49, epoch=19, epochs_scored=20, schedule_epochs=20, seed=42,
         rule="Uni-Sign's own fine-tuning protocol: 20-epoch cosine schedule, checkpoint with the best dev accuracy",
         evaluated="re-evaluation of the saved best checkpoint (766/940); the per-epoch log reads 81.38 at that epoch",
         log="unisign_20ep/pucp132_s42/log.txt",
         ckpt="unisign_20ep/pucp132_s42/best_checkpoint.pth",
         saved_checkpoint="unisign_20ep/pucp132_s42/best_checkpoint.pth (released as model.pth)"),
    dict(corpus="LSA64", run="our_criterion_2000ep", table_cell="LSA64 Uni-Sign_CSL, our criterion", value="96.25",
         top1=96.25, epoch=100, epochs_scored=200, schedule_epochs=2000, seed=42,
         rule="lowest 80-epoch moving average of dev loss among the first 200 epochs of a 2,000-epoch cosine schedule",
         evaluated="per-epoch log of the 2,000-epoch run (epoch 100); that epoch's checkpoint was not saved",
         log=None, ckpt=None,
         saved_checkpoint="not saved: the 2,000-epoch run kept only its per-epoch log and its best-dev-accuracy "
                          "checkpoint (epoch 33, test 96.56), which is not the epoch the paper's criterion picks"),
    dict(corpus="LSA64", run="original_protocol_20ep_s42", table_cell="LSA64 Uni-Sign_CSL, orig. protocol", value="96.25",
         top1=96.25, top1_per_class=96.25, epoch=17, epochs_scored=20, schedule_epochs=20, seed=42,
         rule="Uni-Sign's own fine-tuning protocol: 20-epoch cosine schedule, checkpoint with the best dev accuracy",
         evaluated="re-evaluation of the saved best checkpoint (308/320); the per-epoch log gives the same 96.25",
         log="unisign_20ep/lsa64_s42/log.txt",
         ckpt="unisign_20ep/lsa64_s42/best_checkpoint.pth",
         saved_checkpoint="unisign_20ep/lsa64_s42/best_checkpoint.pth (released as model.pth)"),
]

UNISIGN_LICENSE = {
    "license": "cc-by-nc-4.0",
    "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
    "derived_from": "Uni-Sign_CSL (Li et al., 'Uni-Sign: Toward Unified Sign Language Understanding at Scale', "
                    "ICLR 2025), stage-1 CSL weights from https://huggingface.co/ZechengLi19/Uni-Sign (CC BY-NC 4.0)",
    "changes": "fine-tuned end to end for isolated sign recognition on this corpus (pose only), see training",
    "terms": "attribution to Uni-Sign and to this work; non-commercial (research) use only, the licence of every "
             "weight in this repository. Uni-Sign's code "
             "(https://github.com/ZechengLi19/Uni-Sign) has no licence file and is not redistributed here; "
             "only our patch (scripts/unisign/unisign_pocketsign.patch) is in the PocketSign repository",
}


def _unisign_license(corpus):
    """LSA64 is CC BY-NC-SA 4.0 (ShareAlike), so the LSA64 fine-tune keeps BY-NC-SA."""
    if corpus != "LSA64":
        return UNISIGN_LICENSE
    return {**UNISIGN_LICENSE, "license": "cc-by-nc-sa-4.0",
            "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
            "terms": UNISIGN_LICENSE["terms"] + ". Trained on LSA64 (CC BY-NC-SA 4.0): released under CC BY-NC-SA 4.0"}
UNISIGN_LOAD = (
    "Uni-Sign code at commit eed438bcb49e30405cd6ccdfcccca330c134e830 with scripts/unisign/unisign_pocketsign.patch: "
    "`bash scripts/unisign/eval.sh model.pth <out_dir>` (runs fine_tuning.py --finetune model.pth --eval, which does "
    "torch.load(path)['model'] and model.load_state_dict(..., strict=True)). Plain PyTorch: "
    "torch.load('model.pth', map_location='cpu', weights_only=True)['model']"
)


def _extract_unisign(src: Path, dst: Path) -> Dict:
    """Write {'model': state_dict} of a Uni-Sign checkpoint (drops everything else); returns what was kept."""
    import torch

    ck = torch.load(str(src), map_location="cpu", weights_only=True)
    sd = ck["model"]
    extra = {k: (v if isinstance(v, (int, float, str)) else type(v).__name__) for k, v in ck.items() if k != "model"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    torch.save({"model": sd}, str(tmp))  # tensors as stored (bfloat16), shared storages kept
    tmp.replace(dst)
    back = torch.load(str(dst), map_location="cpu", weights_only=True)
    if list(back) != ["model"] or list(back["model"]) != list(sd) or not all(
            torch.equal(back["model"][k], v) for k, v in sd.items()):
        raise SystemExit(f"{dst}: re-saved Uni-Sign weights differ from {src.name}")
    dtypes = sorted({str(v.dtype).replace("torch.", "") for v in sd.values()})
    return {"epoch": ck.get("epoch"), "num_tensors": len(sd), "dtypes": dtypes, "stripped": extra,
            "params": int(sum(v.numel() for v in sd.values() if v.is_floating_point()))}


# ONNX exports found in the authors' browser benchmark. PocketSign.onnx holds exactly the weights of
# v2_wlasl100_bucket (seed 379; checked initializer by initializer), input [1, 55, 192] (fixed T = 55).
ONNX = [
    dict(path="onnx/pocketsign_WLASL100.onnx", src="PocketSign.onnx", corpus="WLASL100", model="pocketsign",
         seed=379, run="v2_wlasl100_bucket", paper_table="Table 5",
         paper_cell="Table 5: PocketSign browser latency (ONNX Runtime Web), WLASL100 seed-379 weights, "
         "input x [1, 55, 192], output logits [1, 100]"),
]

_LEAK = re.compile(r"(/home/|/data/|/mnt/|/scratch/|/Users/)")


# ------------------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _roots(args) -> Dict[str, Path]:
    out = {}
    for name in ROOT_LABELS:
        v = os.environ.get(f"PS_SRC_{name.upper()}")
        if v:
            out[name] = Path(v)
    for item in args.root or []:
        name, _, val = item.partition("=")
        if name not in ROOT_LABELS or not val:
            raise SystemExit(f"--root expects NAME=DIR with NAME in {sorted(ROOT_LABELS)}: {item!r}")
        out[name] = Path(val)
    return out


def _run_dir(root: Path, run: str) -> Path:
    hits = sorted(glob.glob(str(root / run / "*" / "*" / SELECTED)))
    if len(hits) != 1:
        raise FileNotFoundError(f"{run}: expected one {SELECTED}, found {len(hits)}")
    return Path(hits[0]).parent


def _hp(run_dir: Path) -> Dict[str, int]:
    """Run dirs are <hash>-<hidden>-<heads>-<L1>-<L2>-<ffenc>-<ffdec>."""
    m = re.match(r"^[0-9a-f]+-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)$", run_dir.name)
    if not m:
        return {}
    keys = ("hidden_dim", "num_heads", "num_layers_1", "num_layers_2", "dim_feedforward_encoder", "dim_feedforward_decoder")
    return dict(zip(keys, map(int, m.groups())))


def _rel(root_name: str, root: Path, path: Path) -> str:
    return f"{ROOT_LABELS[root_name]}/{path.relative_to(root).as_posix()}"


def _clean_text(text: str) -> Tuple[str, int]:
    n = 0

    def sub(m):
        nonlocal n
        n += 1
        return "<path>/" + m.group(0).rstrip("/").split("/")[-1]

    return re.sub(r"(?:/home|/data|/mnt|/scratch|/Users)/[^\s\"',]+", sub, text), n


def _extract_state_dict(src: Path, dst: Path) -> Dict:
    """Write the plain model_state_dict of a training checkpoint; returns {epoch, params, keys}."""
    import pickle
    import types

    import torch

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, state):
            pass

    class _Unpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "Src" or mod.startswith("Src."):
                return _Stub
            return super().find_class(mod, name)

    pm = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load, __name__="pickle")
    ck = torch.load(str(src), map_location="cpu", pickle_module=pm, weights_only=False)
    sd = {k: v.detach().clone().contiguous() for k, v in ck["model_state_dict"].items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    torch.save(sd, str(tmp))
    tmp.replace(dst)
    torch.load(str(dst), map_location="cpu", weights_only=True)  # must load without pickled objects
    params = sum(v.numel() for k, v in sd.items() if not k.endswith("positional_encoder.pe"))
    return {"epoch": ck.get("epoch"), "params": int(params), "num_tensors": len(sd)}


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(os.path.abspath(src), dst)


def _write(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    dst.write_text(text, encoding="utf-8")


def _stage_json(src: Path, dst: Path, notes: List[str]) -> None:
    text = src.read_text(encoding="utf-8")
    clean, n = _clean_text(text)
    if n:
        _write(dst, clean)
        notes.append(f"sanitized {n} path(s) in {dst.name} of {dst.parent}")
    else:
        _link(src, dst)


def _labels(run_dir: Path) -> Dict[str, str]:
    p = run_dir / "inv_dict_labels_dataset.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {str(k): v for k, v in sorted(d.items(), key=lambda kv: int(kv[0]))}


def _config(r: Run, run_dir: Path, info: Dict, metrics: Dict) -> Dict:
    hp = _hp(run_dir)
    if "dim_feedforward_encoder" in r.args:
        hp["dim_feedforward_encoder"] = r.args["dim_feedforward_encoder"]
    paper_name, what = ARCHS[r.arch]
    args = dict(RECIPE)
    args.update({k: v for k, v in r.args.items()})
    labels = _labels(run_dir)
    return {
        "paper": PAPER,
        "corpus": r.corpus,
        "model": r.model,
        "paper_model": paper_name if r.model == "pocketsign" or r.arch != "signert" else f"{paper_name} ({r.model})",
        "description": what,
        "code_model_name": r.arch,
        "run": r.run,
        "seed": r.seed,
        "build_model": dict(name=r.arch, num_classes=len(labels) or None, **hp, dropout=0.3,
                            **({"gate_mode": r.args["gate_mode"]} if "gate_mode" in r.args else {})),
        "input": "[B, T, 192]: 96 RTMPose keypoints (points_96.csv order) x (x, y), coordinates divided by "
                 "frame width / height, unreliable keypoints set to 0; pre-norm encoder layers",
        "num_parameters": info["params"],
        "training": args,
        "checkpoint_selection": SELECTION_RULE,
        "checkpoint_epoch": info["epoch"],
        "data": DATA_FILES[r.corpus],
        "test_top1": round(100 * metrics["test_loss_acc"], 4),
        "test_top5": round(100 * metrics["test_loss_top5_acc"], 4),
        "test_top1_per_class": round(100 * metrics.get("test_loss_Per-Class Top-1", float("nan")), 4),
        "paper_cells": [{"table": t, "cell": c, "value": v} for t, c, v in r.cells],
        "note": r.note,
        "state_dict": "model.pth is a plain state_dict; parameter names follow the original code "
                      "(importance_predictor = keypoint gate, linear_class = classifier)",
        "id2label": labels,
    }


def _check_cells(r: Run, top1: float, top5: float) -> List[str]:
    bad = []
    for t, c, v in r.cells:
        if t == "Table 2":
            a, b = (float(x) for x in v.split("/"))
            if abs(round(top1, 2) - a) > 1e-6 or abs(round(top5, 2) - b) > 1e-6:
                bad.append(f"{r.run}: {t} {c} = {v}, run gives {top1:.2f} / {top5:.2f}")
        elif t in ("Table 3", "Table 4", "Section 4.2.2"):
            a = float(v.split()[0])
            if abs(round(top1, 2) - a) > 1e-6:
                bad.append(f"{r.run}: {t} {c} = {v}, run gives {top1:.2f}")
    return bad


def _legacy_metrics(csv_path: Path) -> Dict:
    rows = list(csv.DictReader(open(csv_path, newline="")))
    ok = sum(int(float(x["test_loss_n_success"])) for x in rows)
    ok5 = sum(int(float(x["test_loss_n_top5_success"])) for x in rows)
    n = sum(int(float(x["test_loss_n_total"])) for x in rows)
    pc = sum(float(x["test_loss_gloss_acc"]) for x in rows) / len(rows)
    return {"test_Per-Inst Top-1": ok / n, "test_Per-Inst Top-5": ok5 / n, "test_Per-Class Top-1": pc,
            "test_n_correct": ok, "test_n": n}


def _seed_check(runs: List[Run], top1: Dict[str, float]) -> List[str]:
    """Recompute every Table 6 mean +- sd from the runs that carry the cell."""
    import statistics as st

    groups: Dict[Tuple[str, str], List[float]] = {}
    for r in runs:
        for t, c, v in r.cells:
            if t == "Table 6":
                groups.setdefault((c, v), []).append(top1[r.run])
    out = []
    for (c, v), xs in sorted(groups.items()):
        m, s = st.mean(xs), st.stdev(xs)
        pm, ps = (float(x) for x in v.split("+-"))
        flag = "" if abs(round(m, 2) - pm) < 1e-6 and abs(round(s, 2) - ps) <= 0.011 else "  <-- MISMATCH"
        out.append(f"{c}: paper {v}; runs {', '.join(f'{x:.2f}' for x in xs)} -> {m:.3f} +- {s:.3f}{flag}")
    return out


def build(args) -> Dict:
    roots = _roots(args)
    staging = Path(args.staging) if args.staging else None
    dry = args.dry_run
    if not dry and staging is None:
        raise SystemExit("--staging is required")
    runs = _inventory()
    rows: List[Dict] = []
    notes: List[str] = []
    problems: List[str] = []
    top1s: Dict[str, float] = {}
    if not dry and args.clean and staging.exists():
        for sub in ("WLASL100", "MSASL100", "LSP-132", "LSA64", "onnx"):
            if (staging / sub).exists():
                shutil.rmtree(staging / sub)

    def add(path: str, file: Path, **kw):
        rows.append(dict(path=path, _file=file, **kw))

    for r in runs:
        if r.root not in roots:
            problems.append(f"{r.run}: no --root {r.root}")
            continue
        try:
            d = _run_dir(roots[r.root], r.run)
        except FileNotFoundError as e:
            problems.append(str(e))
            continue
        metrics = json.loads((d / "final_metrics.json").read_text())
        top1, top5 = 100 * metrics["test_loss_acc"], 100 * metrics["test_loss_top5_acc"]
        top1s[r.run] = top1
        problems += _check_cells(r, top1, top5)
        common = dict(corpus=r.corpus, model=r.model, seed=r.seed, paper_table=r.paper_table,
                      paper_cell=r.paper_cell, metric_top1=f"{top1:.2f}")
        ck = d / SELECTED
        if dry:
            info = {"epoch": None, "params": 0}
        else:
            info = _extract_state_dict(ck, staging / r.prefix / "model.pth")
            _stage_json(d / "final_metrics.json", staging / r.prefix / "final_metrics.json", notes)
            cfg = json.dumps(_config(r, d, info, metrics), indent=1, ensure_ascii=False) + "\n"
            _write(staging / r.prefix / "config.json", cfg)
        src = _rel(r.root, roots[r.root], ck)
        add(f"{r.prefix}/model.pth", ck if dry else staging / r.prefix / "model.pth",
            source_path=f"{src} (model_state_dict only)", **common)
        add(f"{r.prefix}/final_metrics.json", d / "final_metrics.json",
            source_path=_rel(r.root, roots[r.root], d / "final_metrics.json"), **common)
        add(f"{r.prefix}/config.json", None if dry else staging / r.prefix / "config.json",
            source_path="generated by hf/upload_checkpoints.py", **common)

    # metrics-only: Table 4 WLASL100 / MSASL100 (earlier code version)
    for corpus, model, run, rel, arch, value in METRICS_ONLY:
        prefix = f"{corpus}/{model}/{run}"
        cell = ("Table 4", f"{corpus} {model.replace('ablation_', '').replace('_', ' ')} (earlier code version), top-1", value)
        common = dict(corpus=corpus, model=model, seed="", paper_table="Table 4", paper_cell=f"Table 4: {cell[1]} = {value}")
        if "legacy" not in roots:
            problems.append(f"{run}: no --root legacy")
            continue
        csv_path = roots["legacy"] / rel / "df_merged_best_test_loss.csv"
        if not csv_path.exists():
            problems.append(f"{run}: missing {csv_path.name}")
            continue
        m = _legacy_metrics(csv_path)
        top1 = 100 * m["test_Per-Inst Top-1"]
        if abs(round(top1, 2) - float(value)) > 1e-6:
            problems.append(f"{run}: Table 4 {corpus} {model} = {value}, CSV gives {top1:.2f}")
        common["metric_top1"] = f"{top1:.2f}"
        hp = _hp(Path(rel))
        cfg = {
            "paper": PAPER, "corpus": corpus, "model": model, "code_model_name": arch, "run": run,
            "description": ARCHS[arch][1], "architecture": hp, "weights_released": False,
            "why_no_weights": (
                "Trained by an earlier version of the code (the SignERT record behind the paper's Table 4 rows for "
                "WLASL100 / MSASL100). The number is the test accuracy at the lowest-validation-loss checkpoint, "
                "recorded in that run's per-gloss CSV; the weight file saved next to it (checkpoint_best_model.pth) "
                "does not reproduce it with the released code (re-scored top-1 %.2f with padding masked, %.2f with "
                "the earlier unmasked padding)." % LEGACY_EVAL[run]),
            "paper_cells": [{"table": cell[0], "cell": cell[1], "value": value}],
            "test_metrics_from": "df_merged_best_test_loss.csv (per-gloss counts at the lowest-validation-loss checkpoint)",
        }
        if corpus == "MSASL100":
            cfg["note"] = "3.35M-parameter configuration (6 layers, 64 heads, FF 1024), as the Table 4 caption says."
        d = roots["legacy"] / rel
        lab = d / "dict_labels_dataset.json"
        wid, wep, wtop1, wdiff = WANDB_T4[run]
        wck = roots["wandb"] / wid / "checkpoint_best_loss_model_meanw.pth" if "wandb" in roots else None
        if wck is not None and wck.exists():
            ck, kind = wck, "wandb"
            cfg.pop("why_no_weights")
            cfg["weights_released"] = True
            cfg["weights"] = {
                "file": "model.pth (plain state_dict of checkpoint_best_loss_model_meanw.pth)",
                "selection": "lowest validation loss (the checkpoint the Table 4 number comes from)",
                "source": f"W&B sign-language-processing/improvingISLR run {wid}, artifact "
                          f"best-test_loss_model_{wid}.pth:v4 (final version; deleted from disk 2026-10-09)",
                "trained": "May 2025, earlier SignERT code version (not public)",
                "test_top1_rescored_original_code": wtop1,
                "test_eval_batch_size": 64,
                "test_top1_at_batch_16": wdiff,
                "evaluation_note": "earlier code version: padding frames are not masked in the pooling "
                                   "(legacy_pad_pooling=1), so the score depends on the test batch size; with batch 64 "
                                   "(the original test batch, evaluate_checkpoint.py's default) it equals the paper's "
                                   "number. Re-training with the released code gives similar but not identical numbers",
            }
            top1_w = wtop1
        else:
            ck, kind = d / "checkpoint_best_model.pth", "archive"
            if "wandb" in roots:
                problems.append(f"{run}: W&B checkpoint missing ({wid}); falling back to the archive file")
            top1_w = LEGACY_EVAL[run][0]
            cfg["weights_released"] = "archive"
            cfg["archived_weights"] = {
                "file": "model.pth (plain state_dict of checkpoint_best_model.pth)",
                "selection": "best validation accuracy of the earlier code version, not the lowest-validation-loss "
                             "checkpoint the Table 4 number comes from",
                "test_top1_rescored": {"released_code_padding_masked": LEGACY_EVAL[run][0],
                                       "earlier_code_unmasked_padding": LEGACY_EVAL[run][1]},
            }
        has_ck = ck.exists() and lab.exists()
        if not dry:
            if has_ck:
                info = _extract_state_dict(ck, staging / prefix / "model.pth")
                (cfg["weights"] if kind == "wandb" else cfg["archived_weights"]).update(
                    num_parameters=info["params"], checkpoint_epoch=info["epoch"])
                cfg["id2label"] = _labels(d)
                _stage_json(lab, staging / prefix / "dict_labels_dataset.json", notes)
                _link(d / "df_merged_best_test_loss.csv", staging / prefix / "df_merged_best_test_loss.csv")
            _write(staging / prefix / "final_metrics.json", json.dumps(m, indent=1) + "\n")
            _write(staging / prefix / "config.json", json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
        if has_ck:
            arch_kw = dict(common, metric_top1=f"{top1_w:.2f}")
            src = (f"W&B improvingISLR/{wid} artifact best-test_loss_model_{wid}.pth:v4 (model_state_dict only)"
                   if kind == "wandb" else f"{ROOT_LABELS['legacy']}/{rel}/checkpoint_best_model.pth "
                   "(model_state_dict only; archive, best-val-acc, not the Table 4 checkpoint)")
            add(f"{prefix}/model.pth", ck if dry else staging / prefix / "model.pth", source_path=src, **arch_kw)
            add(f"{prefix}/dict_labels_dataset.json", lab, source_path=f"{ROOT_LABELS['legacy']}/{rel}/{lab.name}", **common)
            add(f"{prefix}/df_merged_best_test_loss.csv", csv_path,
                source_path=f"{ROOT_LABELS['legacy']}/{rel}/df_merged_best_test_loss.csv", **common)
        add(f"{prefix}/final_metrics.json", None if dry else staging / prefix / "final_metrics.json",
            source_path=f"{ROOT_LABELS['legacy']}/{rel}/df_merged_best_test_loss.csv (recomputed)", **common)
        add(f"{prefix}/config.json", None if dry else staging / prefix / "config.json",
            source_path="generated by hf/upload_checkpoints.py", **common)

    # Section 4.4 / Figures 3-4: earlier-code-version checkpoint (weights + labels + config)
    for it in INTERPRETABILITY:
        prefix = f"{it['corpus']}/{it['model']}/{it['run']}"
        common = dict(corpus=it["corpus"], model=it["model"], seed="", paper_table=it["paper_table"],
                      paper_cell=it["paper_cell"], metric_top1=f"{it['top1']:.2f}")
        if it["root"] not in roots or not (roots[it["root"]] / it["rel"] / it["ckpt"]).exists():
            problems.append(f"{it['run']}: missing {it['root']}/{it['rel']}/{it['ckpt']}")
            continue
        d = roots[it["root"]] / it["rel"]
        ck, lab = d / it["ckpt"], d / "dict_labels_dataset.json"
        if not dry:
            info = _extract_state_dict(ck, staging / prefix / "model.pth")
            _stage_json(lab, staging / prefix / "dict_labels_dataset.json", notes)
            cfg = {
                "paper": PAPER, "corpus": it["corpus"], "model": it["model"], "paper_model": "PocketSign",
                "description": ARCHS["signert"][1], "code_model_name": "signert", "run": it["run"],
                "build_model": dict(name="signert", num_classes=len(_labels(d)), **_hp(d), dropout=0.3),
                "num_parameters": info["params"], "checkpoint_epoch": info["epoch"],
                "checkpoint_selection": "checkpoint_best_model.pth of the earlier code version (the SignERT record); "
                                        "its test top-1 equals the record's lowest-validation-loss row",
                "experiment_group": it["rel"].split("/")[0],
                "data": DATA_FILES[it["corpus"]],
                "test_top1": it["top1"],
                "test_top1_evaluated": "re-scored with the released code (pocketsign.models, padding masked), 210/258",
                "paper_cells": [{"table": it["paper_table"], "cell": it["paper_cell"].split(": ", 1)[1], "value": "-"}],
                "note": "Not a Table 2 / Table 6 run: the WLASL100 checkpoint the paper's interpretability analysis "
                        "(Section 4.4, Figures 3 and 4) used. Earlier code version: positional_encoder.pe holds 1,000 "
                        "positions (pocketsign.checkpoint.adapt_state_dict accepts it). Reproduce with "
                        "scripts/eval/asllex_handedness.py --run-dir <this folder>.",
                "state_dict": "model.pth is a plain state_dict; parameter names follow the original code "
                              "(importance_predictor = keypoint gate, linear_class = classifier)",
                "id2label": _labels(d),
            }
            _write(staging / prefix / "config.json", json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
        src = _rel(it["root"], roots[it["root"]], ck)
        add(f"{prefix}/model.pth", ck if dry else staging / prefix / "model.pth",
            source_path=f"{src} (model_state_dict only)", **common)
        add(f"{prefix}/dict_labels_dataset.json", lab, source_path=_rel(it["root"], roots[it["root"]], lab), **common)
        add(f"{prefix}/config.json", None if dry else staging / prefix / "config.json",
            source_path="generated by hf/upload_checkpoints.py", **common)

    # Uni-Sign_CSL (Table 3): weights (3 of 4 cells) + metrics + per-epoch logs
    for u in UNISIGN:
        prefix = f"{u['corpus']}/unisign_csl/{u['run']}"
        common = dict(corpus=u["corpus"], model="unisign_csl", seed=u["seed"], paper_table="Table 3",
                      paper_cell=f"Table 3: {u['table_cell']} = {u['value']}", metric_top1=f"{u['top1']:.2f}")
        m = {k: u[k] for k in ("top1", "top1_per_class", "epoch", "epochs_scored", "schedule_epochs") if k in u}
        m = {("test_" + k if k.startswith("top1") else k): v for k, v in m.items()}
        cfg = {"paper": PAPER, "corpus": u["corpus"], "model": "Uni-Sign_CSL (587.75M, pose-only, fine-tuned from the "
               "released CSL weights)", "run": u["run"], "seed": u["seed"], "checkpoint_selection": u["rule"],
               "evaluated": u["evaluated"], "weights_released": False,
               "why_no_weights": u["saved_checkpoint"],
               "saved_checkpoint": u["saved_checkpoint"], "license": _unisign_license(u["corpus"]),
               "training": {"optimizer": "adamw", "lr": 3e-4, "batch_size": 8, "schedule": "cosine",
                            "epochs": u["schedule_epochs"]},
               "paper_cells": [{"table": "Table 3", "cell": u["table_cell"], "value": u["value"]}]}
        ck = roots["unisign"] / u["ckpt"] if u.get("ckpt") and "unisign" in roots else None
        if u.get("ckpt") and (ck is None or not ck.exists()):
            problems.append(f"Uni-Sign checkpoint missing: {u['ckpt']}")
            ck = None
        if ck is not None:
            cfg.pop("why_no_weights")
            cfg["weights_released"] = True
            w = {"file": "model.pth", "format": "{'model': state_dict}, Uni-Sign's own checkpoint layout",
                 "source": _rel("unisign", roots["unisign"], ck), "checkpoint_epoch": u["epoch"],
                 "selection": u["rule"], "test_top1": u["top1"], "paper_value": u["value"], "load": UNISIGN_LOAD}
            if not dry:
                info = _extract_unisign(ck, staging / prefix / "model.pth")
                if info["epoch"] is not None and info["epoch"] != u["epoch"]:
                    problems.append(f"{u['run']}: checkpoint epoch {info['epoch']} != {u['epoch']}")
                w.update(num_tensors=info["num_tensors"], state_dict_float_elements=info["params"],
                         state_dict_note="sum over every floating tensor of the state_dict (mT5 shared embedding, "
                                         "encoder / decoder embed_tokens and lm_head counted separately); the paper's "
                                         "587.75M is Uni-Sign's own n_parameters",
                         dtypes=info["dtypes"],
                         stripped=(f"dropped non-weight keys {info['stripped']}" if info["stripped"] else
                                   "nothing: the source file held only 'model' (no optimiser / scheduler state)"))
            cfg["weights"] = w
            add(f"{prefix}/model.pth", ck if dry else staging / prefix / "model.pth",
                source_path=f"{_rel('unisign', roots['unisign'], ck)} (model weights only)", **common)
        if not dry:
            _write(staging / prefix / "final_metrics.json", json.dumps(m, indent=1) + "\n")
            _write(staging / prefix / "config.json", json.dumps(cfg, indent=1) + "\n")
        add(f"{prefix}/final_metrics.json", None if dry else staging / prefix / "final_metrics.json",
            source_path="Uni-Sign log / evaluation (summarised)", **common)
        add(f"{prefix}/config.json", None if dry else staging / prefix / "config.json",
            source_path="generated by hf/upload_checkpoints.py", **common)
        if u["log"]:
            if "unisign" not in roots or not (roots["unisign"] / u["log"]).exists():
                problems.append(f"Uni-Sign log missing: {u['log']}")
            else:
                src = roots["unisign"] / u["log"]
                if not dry:
                    _stage_json(src, staging / prefix / "train_log.jsonl", notes)
                add(f"{prefix}/train_log.jsonl", src if dry else staging / prefix / "train_log.jsonl",
                    source_path=_rel("unisign", roots["unisign"], src), **common)

    # ONNX
    for o in ONNX:
        if "onnx" not in roots or not (roots["onnx"] / o["src"]).exists():
            problems.append(f"ONNX source missing: {o['src']}")
            continue
        src = roots["onnx"] / o["src"]
        if not dry:
            _link(src, staging / o["path"])
        add(o["path"], src if dry else staging / o["path"], corpus=o["corpus"], model=o["model"], seed=o["seed"],
            paper_table=o["paper_table"], paper_cell=o["paper_cell"],
            metric_top1=f"{top1s.get(o['run'], float('nan')):.2f}", source_path=_rel("onnx", roots["onnx"], src))

    # sizes, hashes, manifest
    total = 0
    for r in rows:
        f = r.pop("_file")
        if f is None or not Path(f).exists():
            r["size"], r["sha256"] = "", ""
            continue
        r["size"] = Path(f).stat().st_size
        total += r["size"]
        r["sha256"] = "" if dry else sha256(Path(f))
    for r in rows:
        if _LEAK.search(" ".join(str(r.get(c, "")) for c in MANIFEST_COLS)):
            raise SystemExit(f"leak check failed in the manifest row of {r['path']}")
    if not dry:
        with open(staging / "MANIFEST.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda x: x["path"]):
                w.writerow(r)
        card = HERE / "model_card.md"
        if card.exists():
            _write(staging / "README.md", card.read_text(encoding="utf-8"))
        else:
            problems.append("hf/model_card.md is missing")
        for p in staging.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".csv", ".md") and _LEAK.search(p.read_text(encoding="utf-8")):
                raise SystemExit(f"leak check failed in {p.relative_to(staging)}")
    return {
        "files": len(rows),
        "checkpoints": sum(1 for r in rows if r["path"].endswith("model.pth")),
        "total_bytes": total,
        "total_gb": round(total / 1e9, 3),
        "table6_check": _seed_check(runs, top1s) if top1s else [],
        "problems": problems,
        "notes": notes,
        "staging": str(staging) if staging else None,
    }


# ------------------------------------------------------------------------------------------------------
def _token(env_file: Optional[str]) -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not tok and env_file and Path(env_file).is_file():
        from dotenv import dotenv_values

        vals = dotenv_values(env_file)
        tok = vals.get("HUGGINGFACE_TOKEN") or vals.get("HF_TOKEN")
    if not tok:
        raise SystemExit("no HF_TOKEN / HUGGINGFACE_TOKEN in the environment or --env-file")
    return tok


def _api(args):
    from huggingface_hub import HfApi

    return HfApi(token=_token(args.env_file))


def _require_private(api, repo_id: str) -> None:
    if not api.repo_info(repo_id, repo_type="model").private:
        raise SystemExit(f"{repo_id} is PUBLIC; refusing to write before the paper is accepted")


def upload(args) -> None:
    api = _api(args)
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    _require_private(api, args.repo_id)
    info = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=args.staging,
        ignore_patterns=[".cache/**", ".*", "**/*.part"],
        commit_message=args.message,
    )
    print("committed", getattr(info, "oid", info))
    _require_private(api, args.repo_id)


def _remote_files(api, repo_id: str) -> Dict[str, Tuple[Optional[int], Optional[str]]]:
    info = api.repo_info(repo_id, repo_type="model", files_metadata=True)
    out = {}
    for s in info.siblings:
        lfs = getattr(s, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if sha is None and isinstance(lfs, dict):
            sha = lfs.get("sha256")
        out[s.rfilename] = (s.size, sha)
    return out


def verify(args) -> None:
    """Remote vs MANIFEST.csv and vs the local staging tree: sha256 + size of every file. Exit 1 on failure."""
    from huggingface_hub import hf_hub_download

    api = _api(args)
    info = api.repo_info(args.repo_id, repo_type="model")
    remote = _remote_files(api, args.repo_id)
    staging = Path(args.staging) if args.staging else None
    with tempfile.TemporaryDirectory() as tmp:
        man_path = hf_hub_download(args.repo_id, "MANIFEST.csv", token=api.token, local_dir=tmp)
        with open(man_path, newline="") as fh:
            man = {r["path"]: r for r in csv.DictReader(fh)}
        problems: Dict[str, List[str]] = {"missing_remote": [], "unexpected_remote": [], "mismatch": [],
                                          "staging_differs": [], "manifest_vs_staging": []}
        for p, r in man.items():
            if p not in remote:
                problems["missing_remote"].append(p)
                continue
            size, sha = remote[p]
            if sha is None:  # regular (non-LFS) git file: download and hash
                sha = sha256(Path(hf_hub_download(args.repo_id, p, token=api.token, local_dir=tmp)))
            if sha != r["sha256"] or (size is not None and str(size) != str(r["size"])):
                problems["mismatch"].append(f"{p}: remote {size}/{sha[:12]} manifest {r['size']}/{r['sha256'][:12]}")
            if staging is not None:
                lp = staging / p
                if not lp.exists() or lp.stat().st_size != int(r["size"]) or sha256(lp) != sha:
                    problems["staging_differs"].append(p)
        problems["unexpected_remote"] = sorted(set(remote) - set(man) - set(EXTRA_FILES))
        for name in ("README.md", "MANIFEST.csv"):
            if name not in remote:
                problems["missing_remote"].append(name)
            elif staging is not None and (staging / name).exists():
                got = sha256(Path(hf_hub_download(args.repo_id, name, token=api.token, local_dir=tmp)))
                if got != sha256(staging / name):
                    problems["staging_differs"].append(name)
    exp = {r.prefix + "/model.pth" for r in _inventory()}
    problems["manifest_vs_staging"] = sorted(exp - set(man))
    ok = bool(info.private) and not any(problems.values())
    print(json.dumps({
        "repo": args.repo_id, "sha": info.sha, "private": info.private, "remote_files": len(remote),
        "manifest_rows": len(man), "remote_gb": round(sum((s or 0) for s, _ in remote.values()) / 1e9, 3),
        **{k: v for k, v in problems.items()}, "missing": len(problems["missing_remote"]),
        "mismatched": len(problems["mismatch"]), "ok": ok}, indent=1))
    if not ok:
        raise SystemExit(1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", help="NAME=DIR source tree (fc, ps, legacy, unisign, onnx); "
                    "or $PS_SRC_<NAME>")
    ap.add_argument("--staging", default=os.environ.get("PS_HF_STAGING"), help="staging dir; $PS_HF_STAGING")
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--env-file", default=os.environ.get("PS_ENV_FILE", ".env"),
                    help="file with HUGGINGFACE_TOKEN= (used only if the environment has no token)")
    ap.add_argument("--message", default="PocketSign paper checkpoints, metrics and MANIFEST.csv")
    ap.add_argument("--dry-run", action="store_true", help="resolve the inventory and check the cells; write nothing")
    ap.add_argument("--build", action="store_true", help="build the staging tree and MANIFEST.csv (needs torch)")
    ap.add_argument("--clean", action="store_true", help="with --build: remove the staged corpus folders first")
    ap.add_argument("--upload", action="store_true", help="create the private repo and upload the staging tree")
    ap.add_argument("--verify", action="store_true", help="check every remote file (sha256 + size)")
    args = ap.parse_args(argv)
    if not (args.dry_run or args.build or args.upload or args.verify):
        args.dry_run = True
    if args.dry_run or args.build:
        rep = build(args)
        print(json.dumps(rep, indent=1))
        if rep["problems"]:
            print("WARNING: problems, see above", file=sys.stderr)
            if args.build:
                raise SystemExit(1)
    if args.upload:
        if not args.staging:
            ap.error("--staging is required")
        upload(args)
    if args.verify:
        verify(args)


if __name__ == "__main__":
    main()
