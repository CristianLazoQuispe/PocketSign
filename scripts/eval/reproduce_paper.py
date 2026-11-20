"""One command from the Hugging Face releases to the paper's numbers.

Downloads what the selected tables need (weights from `CristianLazoQuispe/PocketSign-models`, the test split of
each corpus from `CristianLazoQuispe/LSP-132-pose` or `CristianLazoQuispe/pose-action-recognition`), re-scores
every released `model.pth` of those tables on its test split with `evaluate_checkpoint.py`, and prints, per
run and per paper cell, the published number next to the reproduced one.

    python scripts/eval/reproduce_paper.py --table 2            # Table 2 (also: 3 4 4.2.2 5 6 4.4)
    python scripts/eval/reproduce_paper.py --table all --report outputs/eval/reproduction_report.md

What is compared:

* every run: reproduced test top-1 against the paper value (`metric_top1` of `MANIFEST.csv` where the paper
  prints no number for that run);
* Table 3 Uni-Sign_CSL rows: not re-scored here (scripts/unisign/eval.sh); their released metric vs the paper;
* Table 6: mean +- sd over the released seeds against the printed mean +- sd;
* Table 5: parameter counts, and the released ONNX export against the PyTorch weights it was made from
  (logits on every WLASL100 test clip, cropped or zero-padded to the export's 55 frames);
* Section 4.4 (`4.4`): `asllex_handedness.py` on the released interpretability checkpoint.

Two kinds of run need more than a plain re-score, and both are handled from the run's own `config.json`:

* the Table 4 WLASL100 / MSASL100 `legacy_*` runs were trained with a gate / mean-pooling that averages
  padded frames; they are scored with `--legacy-pad-pooling 1` and the training
  batch size (64, `--batch-size`), because their output then depends on which clips share a batch;
* the graph baselines (GCN-BERT*, Pose-TGCN*) read a random 50-frame crop of longer clips, drawn from the
  global RNG at the end of training, so the crop of the training-time test pass cannot be replayed: they are scored
  with `--crop-seeds` seeds (379, 380, ...) and the released value is checked to lie within that range.

Table 5 needs onnxruntime (`pip install -e '.[onnx]'`).
Paths: `$PS_OUTPUT_ROOT` / `$PS_DATA_ROOT` (environment or `.env`), or `--output-root` / `--data-root`.
Set `HF_TOKEN` to access private Hugging Face repositories.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import re
import statistics
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO / "src", HERE, REPO / "scripts"):
    sys.path.insert(0, str(_p))

TABLES = {
    "2": "Table 2",
    "3": "Table 3",
    "4": "Table 4",
    "4.2.2": "Section 4.2.2",
    "5": "Table 5",
    "6": "Table 6",
    "4.4": "Fig3-4, Sec4.4",
}
ONNX_FILE = "onnx/pocketsign_WLASL100.onnx"
UNISIGN = "unisign_csl"  # Uni-Sign fine-tunes: scored with scripts/unisign/eval.sh, not here
PAPER_PARAMS_M = {"pocketsign": 0.61, "silt": 1.07, "spoter": 1.07, "gcn_bert": 1.88, "pose_tgcn": 3.60}  # Table 5
TOL = 0.01
warnings.filterwarnings("ignore", message="enable_nested_tensor")


def _quiet(fn, *args, **kw):
    """Run `fn` with its stdout / stderr (progress bars, dataset messages) swallowed."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args, **kw)


# ----------------------------------------------------------------------------------------------- downloads
def read_manifest(repo_id, revision, token):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, "MANIFEST.csv", revision=revision, token=token)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def row_tables(row):
    return {t.strip() for t in row["paper_table"].split(";")}


def select_rows(rows, wanted):
    """(PocketSign-pipeline model.pth rows to score, one row per Uni-Sign run) of the wanted tables."""
    picked = [r for r in rows if row_tables(r) & wanted]
    pths = [r for r in picked if r["path"].endswith("model.pth") and r["model"] != UNISIGN]
    unisign = {}
    for r in picked:
        if r["model"] == UNISIGN:
            unisign.setdefault(r["path"].rsplit("/", 1)[0], r)
    return pths, [unisign[k] for k in sorted(unisign)]


def unisign_record(row):
    """Released metric of a Uni-Sign run next to the paper value from its manifest `paper_cell`."""
    m = re.search(r"Table 3:[^;]*=\s*([\d.]+)", row["paper_cell"])
    return {"path": row["path"].rsplit("/", 1)[0], "corpus": row["corpus"], "model": row["model"],
            "run": row["path"].split("/")[-2], "paper": float(m.group(1)) if m else None,
            "released": float(row["metric_top1"]) if row["metric_top1"] else None}


def ensure_test_split(corpus, token):
    """`<split_dir>/<prefix>-Test.hdf5` of `corpus`, downloaded (and for the ASL / LSA corpora, converted from
    the 135-point release) when missing."""
    from pocketsign.config import corpora, split_path

    dst = split_path(corpus, "test")
    if dst.is_file():
        return dst
    c = corpora()[corpus]
    print(f"  data: fetching the {corpus} test split")
    if c.get("hf_dataset"):
        from huggingface_hub import hf_hub_download

        c["split_dir"].mkdir(parents=True, exist_ok=True)
        hf_hub_download(c["hf_dataset"], dst.name, repo_type="dataset", local_dir=str(c["split_dir"]), token=token)
    else:
        import importlib.util

        spec = importlib.util.spec_from_file_location("select_96_from_135",
                                                      REPO / "scripts" / "data" / "select_96_from_135.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main(["--corpus", corpus, "--download", "--splits", "Test"])
    return dst


# ------------------------------------------------------------------------------------------------ scoring
def legacy_padding(cfg):
    """True for runs scored with unmasked padding (`legacy_pad_pooling=1` in their config.json)."""
    return "legacy_pad_pooling=1" in json.dumps(cfg.get("weights", {}))


def model_name(cfg):
    return cfg.get("build_model", {}).get("name") or cfg.get("code_model_name") or "signert"


def count_params(cfg):
    from _common import ARCH_KEYS

    from pocketsign.models import build_model, count_parameters

    hp = {**cfg.get("architecture", {}), **cfg.get("build_model", {})}
    kw = {k: hp[k] for k in ARCH_KEYS if k in hp}
    if "gate_mode" in hp:
        kw["gate_mode"] = hp["gate_mode"]
    n = len(cfg.get("id2label") or {}) or hp.get("num_classes", 100)
    return count_parameters(build_model(model_name(cfg), num_classes=n, **kw))


def paper_value(cfg, table):
    """(top-1, top-5 or None) that the paper prints for this run in `table`, or None."""
    for cell in cfg.get("paper_cells", []):
        if cell.get("table") == table:
            nums = [float(x) for x in re.findall(r"\d+\.\d+", str(cell.get("value", "")))]
            if nums and "+-" not in str(cell.get("value")):
                return nums[0], (nums[1] if len(nums) > 1 else None)
    return None


def score_run(run_dir, split, cfg, a):
    import evaluate_checkpoint

    from pocketsign.models import GRAPH_MODELS

    graph = model_name(cfg) in GRAPH_MODELS
    base = ["--run-dir", str(run_dir), "--split", str(split), "--batch-size", str(a.batch_size),
            "--device", a.device, "--legacy-pad-pooling", "1" if legacy_padding(cfg) else "0"]
    seeds = [379 + i for i in range(a.crop_seeds if graph else 1)]
    res = [_quiet(evaluate_checkpoint.main, base + ["--seed", str(s)]) for s in seeds]
    top1 = [r["top1"] for r in res]
    out = {"top1": top1[0], "top5": res[0]["top5"], "n_clips": res[0]["n_clips"],
           "legacy_pad_pooling": int(legacy_padding(cfg)), "graph": graph}
    if graph:
        out.update(crop_seeds=seeds, crop_top1=top1, crop_mean=statistics.mean(top1), crop_min=min(top1),
                   crop_max=max(top1))
    return out


def status(rec):
    """exact / in crop range / differs by N clips, against the paper value (else the manifest metric)."""
    ref = rec["paper"] if rec.get("paper") is not None else rec["reference"]
    gap = abs(rec["top1"] - ref)
    if gap <= TOL:
        return "exact"
    if rec["graph"]:
        if rec["crop_min"] - TOL <= ref <= rec["crop_max"] + TOL:
            return "in crop range"
        gap = min(abs(rec["crop_min"] - ref), abs(rec["crop_max"] - ref))
    n = max(1, round(gap * rec["n_clips"] / 100)) if rec.get("n_clips") else None
    return "differs" if n is None else f"differs by {n} clip{'s' if n > 1 else ''}"


# ---------------------------------------------------------------------------------------- ONNX / Sec 4.4
def check_onnx(onnx_path, run_dir, split):
    """Released ONNX vs the PyTorch weights it was exported from, on every test clip cropped / padded to the
    export's fixed length."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from _common import load_run_model
    from torch.utils.data import DataLoader

    from pocketsign.data.dataset import SignertDataset
    from pocketsign.data.loader import DataFactory
    from pocketsign.training.args import get_default_args

    model, cfg = load_run_model(run_dir)
    labels = {name: int(i) for i, name in cfg["id2label"].items()}
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    T = int(inp.shape[1])
    args = get_default_args().parse_args([])
    args.model_name, args.num_workers, args.is_right_dominant = "signert", 0, 1
    ds = _quiet(SignertDataset, str(split), transform=None, dict_labels_dataset=labels,
                inv_dict_labels_dataset={v: k for k, v in labels.items()}, device=torch.device("cpu"), args=args)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=DataFactory(args).collate_fn)
    err, agree, hit_onnx, hit_torch, n = 0.0, 0, 0, 0, 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0], int(batch[2][0])
            xt = torch.zeros(1, T, x.shape[2])
            xt[:, : min(T, x.shape[1])] = x[:, :T]
            ref = model(xt, None).numpy()
            got = sess.run(None, {inp.name: xt.numpy()})[0]
            err = max(err, float(np.abs(ref - got).max()))
            agree += int(ref.argmax() == got.argmax())
            hit_onnx += int(got.argmax() == y)
            hit_torch += int(ref.argmax() == y)
            n += 1
    return {"input_shape": [int(s) for s in inp.shape], "clips": n, "max_abs_logit_diff": err,
            "argmax_agreement": agree / n, "top1_onnx_fixed_len": 100 * hit_onnx / n,
            "top1_torch_fixed_len": 100 * hit_torch / n}


def run_asllex(run_dir, split, out):
    import asllex_handedness

    return _quiet(asllex_handedness.main, ["--run-dir", str(run_dir), "--split", str(split), "--out", str(out)])


def asllex_rows(r):
    """(quantity, paper, reproduced) of Section 4.4 / Figures 3-4 (paper values as printed)."""
    fr, lo, lr = r["four_region"], r["left_only"], r["lr_test_four_region_vs_left_only"]
    others = min(fr["p"][k] for k in ("body", "right_hand", "face"))
    f3 = r.get("figure3", {})
    return [
        ("unambiguous signs (one- / two-handed)", "84 (43 / 41)",
         f"{r['n_signs']} ({r['n_one_handed']} / {r['n_two_handed']})"),
        ("4-region model: non-dominant hand p", "0.005", f"{fr['p']['left_hand']:.4f}"),
        ("4-region model: other regions p", ">= 0.14", f"{others:.3f}"),
        ("LR test, 4 regions vs non-dominant hand (3 df)", "p = 0.06", f"chi2 {lr['chi2']:.2f}, p = {lr['p']:.3f}"),
        ("non-dominant hand weight, one- / two-handed", "0.19 / 0.45",
         f"{r['mean_one_handed']['left_hand']:.3f} / {r['mean_two_handed']['left_hand']:.3f}"),
        ("AUC of the non-dominant hand weight", "0.91", f"{lo['auc']:.3f}"),
        ("LOO accuracy vs majority class", "80% vs 51%",
         f"{100 * lo['loo_accuracy']:.1f}% vs {100 * lo['majority_accuracy']:.1f}%"),
        ("Figure 3: CANDY / PAINT left-hand share", "0.01 / 0.41",
         " / ".join(f"{f3[g]['left_hand_share']:.3f}" for g in ("candy", "paint") if g in f3)),
        ("test top-1 of the checkpoint", "-", f"{r['test_top1']:.2f}"),
    ]


# -------------------------------------------------------------------------------------------- reporting
def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def build_report(records, wanted, extra):
    parts = []
    by_table = {}
    for rec in records:
        for t in rec["tables"]:
            by_table.setdefault(t, []).append(rec)

    def graph_note(rec):
        return (f"{_f(rec['crop_mean'])} [{_f(rec['crop_min'])}, {_f(rec['crop_max'])}]" if rec["graph"] else "")

    if "Table 2" in wanted and by_table.get("Table 2"):
        rows = []
        for rec in sorted(by_table["Table 2"], key=lambda r: (r["corpus"], r["model"])):
            p = rec["paper_cells"].get("Table 2") or (None, None)
            rows.append([rec["corpus"], rec["model"], rec["run"], f"{_f(p[0])} / {_f(p[1])}",
                         f"{_f(rec['top1'])} / {_f(rec['top5'])}", graph_note(rec), rec["status"]])
        parts.append("## Table 2 (top-1 / top-5)\n\n" + md_table(
            ["Corpus", "Model", "Run", "Paper", "Reproduced", "Graph crops: mean [min, max]", "Status"], rows))
    for t in ("Table 3", "Table 4", "Section 4.2.2"):
        if t in wanted and by_table.get(t):
            rows = []
            for rec in sorted(by_table[t], key=lambda r: (r["corpus"], r["model"])):
                p = rec["paper_cells"].get(t) or (rec["paper"], None)
                rows.append([rec["corpus"], rec["model"], rec["run"], _f(p[0]), _f(rec["top1"]), rec["status"]])
            parts.append(f"## {t} (top-1)\n\n" + md_table(
                ["Corpus", "Model", "Run", "Paper", "Reproduced", "Status"], rows))
        if t == "Table 3" and t in wanted and extra.get("unisign"):
            rows = [[u["corpus"], u["model"], u["run"], _f(u["paper"]), _f(u["released"])]
                    for u in extra["unisign"]]
            parts.append("## Table 3: Uni-Sign_CSL (released metric, not re-scored; see scripts/unisign/eval.sh)"
                         "\n\n" + md_table(["Corpus", "Model", "Run", "Paper", "Released"], rows))
    if "Table 6" in wanted and by_table.get("Table 6"):
        groups = {}
        for rec in by_table["Table 6"]:
            groups.setdefault((rec["corpus"], rec["model"]), []).append(rec)
        rows = []
        for (corpus, model), recs in sorted(groups.items()):
            m = re.search(r"Table 6:[^;]*?=\s*([\d.]+)\s*\+-\s*([\d.]+)", recs[0]["paper_cell"])
            vals = [r["top1"] for r in recs]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            rows.append([corpus, model, len(recs), f"{m.group(1)} ± {m.group(2)}" if m else "-",
                         f"{statistics.mean(vals):.2f} ± {sd:.2f}", "graph: crop 379" if recs[0]["graph"] else ""])
        parts.append("## Table 6 (mean ± sd of top-1 over seeds)\n\n" + md_table(
            ["Corpus", "Model", "Seeds", "Paper", "Reproduced", "Note"], rows))
    if "Table 5" in wanted:
        rows = [[rec["model"], rec["run"], f"{PAPER_PARAMS_M[rec['model']]:.2f}M", f"{rec['params']:,}",
                 "within 0.01M" if abs(rec["params"] / 1e6 - PAPER_PARAMS_M[rec["model"]]) <= 0.01 + 1e-9
                 else "differs"]
                for rec in sorted(records, key=lambda r: (r["model"], r["run"]))
                if rec["corpus"] == "WLASL100" and rec["model"] in PAPER_PARAMS_M
                and ("Table 5" in rec["tables"] or "Table 2" in rec["tables"])]
        if rows:
            parts.append("## Table 5: parameters (WLASL100, 100-sign head)\n\n" + md_table(
                ["Model", "Run", "Paper", "Reproduced (trainable)", "Status"], rows))
        if extra.get("onnx"):
            o = extra["onnx"]
            parts.append(
                "## Table 5: released ONNX export\n\n"
                f"The released export (fixed `{o['input_shape']}` input) against the PyTorch weights of `{o['run']}`; "
                "the fixed-length top-1 is a consistency check, not a paper number.\n\n" + md_table(
                    ["Check", "Result"],
                    [["input", "x " + str(o["input_shape"])],
                     ["WLASL100 test clips (cropped / zero-padded to the input length)", o["clips"]],
                     ["max abs(ONNX logits - PyTorch logits)", f"{o['max_abs_logit_diff']:.2e}"],
                     ["argmax agreement", f"{100 * o['argmax_agreement']:.2f}%"],
                     ["top-1 at fixed length, ONNX / PyTorch",
                      f"{o['top1_onnx_fixed_len']:.2f} / {o['top1_torch_fixed_len']:.2f}"]]))
    if extra.get("asllex"):
        parts.append("## Section 4.4, Figures 3-4 (ASL-LEX handedness)\n\n" + md_table(
            ["Quantity", "Paper", "Reproduced"], asllex_rows(extra["asllex"])))
    return "\n\n".join(parts) + "\n"


# ------------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", nargs="+", default=["all"], help=f"{' '.join(TABLES)} or all (default)")
    p.add_argument("--repo-id", default="CristianLazoQuispe/PocketSign-models")
    p.add_argument("--revision", default=None, help="commit or tag of the models repo (default: main)")
    p.add_argument("--output-root", default=None, help="default: $PS_OUTPUT_ROOT")
    p.add_argument("--data-root", default=None, help="default: $PS_DATA_ROOT")
    p.add_argument("--device", default="auto", help="auto, cuda or cpu")
    p.add_argument("--batch-size", type=int, default=64, help="64 = the training batch (matters for legacy runs)")
    p.add_argument("--crop-seeds", type=int, default=30, help="crop seeds per graph baseline (GCN-BERT, Pose-TGCN)")
    p.add_argument("--json", default=None, help="write every result here (default: <output root>/eval/...)")
    p.add_argument("--report", default=None, help="also write the Markdown report here")
    a = p.parse_args(argv)

    if a.data_root:
        os.environ["PS_DATA_ROOT"] = a.data_root
    if a.output_root:
        os.environ["PS_OUTPUT_ROOT"] = a.output_root
    import download_checkpoints

    from pocketsign.config import output_root, split_path

    keys = list(TABLES) if "all" in a.table else a.table
    bad = [k for k in keys if k not in TABLES]
    if bad:
        p.error(f"unknown table {bad}; choose from {list(TABLES)} or all")
    wanted = {TABLES[k] for k in keys}
    need_onnx = "Table 5" in wanted
    if need_onnx:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            raise SystemExit("Table 5 checks the released ONNX export and needs onnxruntime: "
                             "pip install -e '.[onnx]' (or leave out table 5)") from None
    token = download_checkpoints._token()
    if token:
        os.environ.setdefault("HF_TOKEN", token)
    root = output_root()
    ckroot = root / "checkpoints"

    rows = read_manifest(a.repo_id, a.revision, token)
    pths, unisign_rows = select_rows(rows, wanted)
    run_prefixes = sorted({r["path"].rsplit("/", 1)[0] for r in pths})
    print(f"{len(pths)} released models in {sorted(wanted)}"
          + (f" (+{len(unisign_rows)} Uni-Sign runs: released metric only)" if unisign_rows else ""))
    dl = ["--repo-id", a.repo_id, "--output-root", str(root), "--run", *[x.split("/")[-1] for x in run_prefixes]]
    if a.revision:
        dl += ["--revision", a.revision]
    if run_prefixes:
        _quiet(download_checkpoints.main, dl)
    if need_onnx:
        _quiet(download_checkpoints.main, ["--repo-id", a.repo_id, "--output-root", str(root), "--table", "5"]
               + (["--revision", a.revision] if a.revision else []))

    records = []
    t0 = time.time()
    for i, r in enumerate(sorted(pths, key=lambda r: r["path"]), 1):
        run_dir = ckroot / r["path"].rsplit("/", 1)[0]
        cfg = json.loads((run_dir / "config.json").read_text())
        split = ensure_test_split(r["corpus"], token)
        res = score_run(run_dir, split, cfg, a)
        cells = {t: paper_value(cfg, t) for t in row_tables(r)}
        cells = {t: v for t, v in cells.items() if v is not None}
        per_run_paper = next((v[0] for t, v in cells.items()), None)
        params_cfg = cfg.get("num_parameters") or cfg.get("weights", {}).get("num_parameters")
        rec = {
            "path": r["path"].rsplit("/", 1)[0], "corpus": r["corpus"], "model": r["model"],
            "run": run_dir.name, "tables": sorted(row_tables(r)), "paper_cell": r["paper_cell"],
            "paper_cells": cells, "paper": per_run_paper, "reference": float(r["metric_top1"]),
            "params": count_params(cfg), "params_config": params_cfg, **res,
        }
        rec["status"] = status(rec)
        records.append(rec)
        crop = f"  crops {rec['crop_mean']:.2f} [{rec['crop_min']:.2f}, {rec['crop_max']:.2f}]" if rec["graph"] else ""
        print(f"[{i}/{len(pths)}] {rec['path']:<58} paper {_f(rec['paper']):>6}  "
              f"reproduced {rec['top1']:6.2f}{crop}  {rec['status']}", flush=True)

    extra = {"unisign": [unisign_record(r) for r in unisign_rows]} if unisign_rows else {}
    out_json = Path(a.json) if a.json else root / "eval" / f"reproduce_{'_'.join(keys)}.json"

    def write_outputs():
        report = build_report(records, wanted, extra)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"records": records, **extra}, indent=1))
        if a.report:
            Path(a.report).parent.mkdir(parents=True, exist_ok=True)
            Path(a.report).write_text(report)
        return report

    write_outputs()  # scores are kept even if a later step fails
    if need_onnx:
        onnx_row = next(r for r in rows if r["path"] == ONNX_FILE)
        # the export of the WLASL100 seed-379 PocketSign weights (Table 5 latency model)
        src = next(x for x in rows if x["path"].endswith("model.pth") and x["corpus"] == onnx_row["corpus"]
                   and x["model"] == "pocketsign" and x["seed"] == onnx_row["seed"] and "Table 5" in row_tables(x))
        extra["onnx"] = check_onnx(ckroot / ONNX_FILE, ckroot / src["path"].rsplit("/", 1)[0],
                                   ensure_test_split(onnx_row["corpus"], token))
        extra["onnx"]["run"] = src["path"].split("/")[-2]
        print("ONNX:", json.dumps(extra["onnx"]))
    if "Fig3-4, Sec4.4" in wanted:
        run = next(r for r in pths if "Fig3-4, Sec4.4" in row_tables(r))
        extra["asllex"] = run_asllex(ckroot / run["path"].rsplit("/", 1)[0], split_path("WLASL100", "test"),
                                     root / "eval" / "asllex.json")

    report = write_outputs()
    print()
    print(report)
    n_bad = sum(rec["status"].startswith("differs") for rec in records)
    print(f"{len(records)} models scored in {time.time() - t0:.0f} s; {n_bad} differ from the paper by more than "
          f"{TOL} points")
    return records, extra


if __name__ == "__main__":
    main()
