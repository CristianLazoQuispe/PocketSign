"""Score one checkpoint on one HDF5 split: top-1 / top-5 (per instance and per class) -> JSON, + per-clip CSV.

Works with the two layouts the project uses:

* a training run folder `<...>/<run hash>-192-4-3-3-64-64/` holding `checkpoint_best_loss_model_meanw.pth`
  and `dict_labels_dataset.json` (the architecture is read from the folder name suffix);
* a released folder `<corpus>/<model>/<run>/` holding `model.pth` and `config.json` (`build_model`: the
  model name and hyper-parameters; `id2label`: the class names).

The clip goes through exactly the evaluation path of training (frame filters, -0.5, padding, mask), so
the numbers match `final_metrics.json` (`test_loss_Per-Inst Top-1` etc.). The graph models (GCN-BERT,
Pose-TGCN) take a random 50-frame crop of longer clips; it is seeded with `--seed`.

    python scripts/eval/evaluate_checkpoint.py --run-dir <run folder> \
        --split '${PS_DATA_ROOT}/LSP-132/combined132-96-Test.hdf5' --out outputs/eval/lsp132.json \
        --predictions outputs/eval/lsp132_preds.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

ARCH_SUFFIX = re.compile(r"-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)$")
ARCH_KEYS = ("hidden_dim", "num_heads", "num_layers_1", "num_layers_2", "dim_feedforward_encoder",
             "dim_feedforward_decoder")
CHECKPOINT_NAMES = ("model.pth", "checkpoint_best_loss_model_meanw.pth")


def read_run(run_dir: Path, model_name: str | None):
    """(state_dict path, config dict, label->index dict) for a training or a released run folder."""
    ckpt = next((run_dir / n for n in CHECKPOINT_NAMES if (run_dir / n).is_file()), None)
    if ckpt is None:
        raise FileNotFoundError(f"no {' or '.join(CHECKPOINT_NAMES)} in {run_dir}")
    cfg = {}
    if (run_dir / "config.json").is_file():
        cfg = json.loads((run_dir / "config.json").read_text())
        # released config.json: `build_model` (`architecture` + `code_model_name` for the earlier code version)
        cfg = {**cfg.get("training", {}), **cfg, **cfg.get("architecture", {}), **cfg.get("build_model", {})}
        if "name" in cfg.get("build_model", {}):
            cfg["model_name"] = cfg["build_model"]["name"]
        elif cfg.get("code_model_name"):
            cfg["model_name"] = cfg["code_model_name"]
    m = ARCH_SUFFIX.search(run_dir.name)
    if m:
        for k, v in zip(ARCH_KEYS, m.groups()):
            cfg.setdefault(k, int(v))
    if model_name:
        cfg["model_name"] = model_name
    labels = None
    if (run_dir / "dict_labels_dataset.json").is_file():
        labels = json.loads((run_dir / "dict_labels_dataset.json").read_text())
    elif cfg.get("id2label"):  # released config.json
        labels = {name: int(i) for i, name in cfg["id2label"].items()}
    elif cfg.get("labels"):
        labels = {name: i for i, name in enumerate(cfg["labels"])}
    return ckpt, cfg, labels


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="run folder (training or released layout)")
    p.add_argument("--split", required=True, help="HDF5 split to score (${PS_DATA_ROOT} is expanded)")
    p.add_argument("--model-name", default=None, help="override config.json / default 'signert'")
    p.add_argument("--train-split", default=None,
                   help="training HDF5, to rebuild the label encoding when the run folder has none")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=379,
                   help="seeds the random 50-frame crop of the graph models (GCN-BERT, Pose-TGCN)")
    p.add_argument("--legacy-pad-pooling", type=int, choices=(0, 1), default=None,
                   help="1: average padded frames in the gate / mean-pooling as the earlier code version did "
                        "(Table 4 WLASL100 / MSASL100 legacy_* runs); default: the run's config, else 0")
    p.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "auto")
    p.add_argument("--trusted", action="store_true",
                   help="allow unpickling a full training checkpoint (only for files you trust)")
    p.add_argument("--out", default=None, help="write the metrics JSON here")
    p.add_argument("--predictions", default=None, help="write per-clip video,label,pred,hit,top5 CSV here")
    a = p.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader

    from pocketsign.checkpoint import adapt_state_dict, load_state_dict
    from pocketsign.config import expand_path
    from pocketsign.data.dataset import SignertDataset
    from pocketsign.data.hdf5 import encode_labels, get_dataset_from_hdf5
    from pocketsign.data.loader import DataFactory
    from pocketsign.models import build_model_from_args
    from pocketsign.training.args import get_default_args
    from pocketsign.training.evaluate import compute_accuracies_paper, evaluate, get_df_stats
    from pocketsign.training.utils import set_seed

    run_dir = expand_path(a.run_dir)
    split = expand_path(a.split)
    ckpt, cfg, labels = read_run(run_dir, a.model_name)
    if labels is None:
        if not a.train_split:
            raise SystemExit("the run folder has no label encoding; pass --train-split <training HDF5>")
        from pocketsign.config import POINTS_96_CSV

        train_labels = get_dataset_from_hdf5(str(expand_path(a.train_split)), str(POINTS_96_CSV))[3]
        labels, _ = encode_labels(train_labels)
    inv = {int(v): k for k, v in labels.items()}

    args = get_default_args().parse_args([])
    for k, v in cfg.items():
        if hasattr(args, k) and k not in ("training_set_path", "validation_set_path", "testing_set_path",
                                          "landmarks_ref", "connections_ref", "path_points"):
            setattr(args, k, v)
    args.num_classes = len(labels)
    args.model_name = cfg.get("model_name", "signert")
    args.batch_size = a.batch_size
    args.seed = a.seed
    args.num_workers = 0
    args.is_right_dominant = int(cfg.get("is_right_dominant", 1))
    if a.legacy_pad_pooling is not None:
        args.legacy_pad_pooling = a.legacy_pad_pooling

    device = torch.device("cuda" if (a.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    g = set_seed(args)
    model, args = build_model_from_args(args)
    state = load_state_dict(ckpt, map_location="cpu", trusted=a.trusted)
    model.load_state_dict(adapt_state_dict(model, state), strict=True)
    model.to(device).eval()

    dataset = SignertDataset(str(split), transform=None, dict_labels_dataset=labels, inv_dict_labels_dataset=inv,
                             device=device, args=args)
    factory = DataFactory(args, device=device, generator=g)
    loader = DataLoader(dataset, shuffle=False, batch_size=a.batch_size, num_workers=0,
                        collate_fn=factory.collate_fn)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    acc, loss, top5, stats, _, _, preds = evaluate([model], loader, criterion, device, args=args, prefix="test",
                                                   return_predictions=True)
    paper = compute_accuracies_paper(get_df_stats(dataset, stats, args.num_classes), "test_")
    result = {
        "run_dir": run_dir.name,
        "checkpoint": ckpt.name,
        "split": split.name,
        "model_name": args.model_name,
        "legacy_pad_pooling": int(getattr(args, "legacy_pad_pooling", 0)),
        "num_classes": args.num_classes,
        "n_clips": len(preds),
        "top1": 100 * paper["test_Per-Inst Top-1"],
        "top5": 100 * paper["test_Per-Inst Top-5"],
        "per_class_top1": 100 * paper["test_Per-Class Top-1"],
        "per_class_top5": 100 * paper["test_Per-Class Top-5"],
        "loss": loss,
    }
    print(json.dumps(result, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1))
    if a.predictions:
        Path(a.predictions).parent.mkdir(parents=True, exist_ok=True)
        with open(a.predictions, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video", "label", "pred", "hit", "top5", "top5_prob"])
            for video, y, top, prob in preds:
                video = str(video)
                if video.endswith("-" + inv[y]):  # the dataset names a clip "<video_name>-<label>"
                    video = video[: -len(inv[y]) - 1]
                w.writerow([os.path.basename(video), inv[y], inv[top[0]], int(top[0] == y),
                            "|".join(inv[t] for t in top), "|".join(f"{q:.4f}" for q in prob)])
    return result


if __name__ == "__main__":
    main()
