"""Table 3 statistics: PocketSign vs Uni-Sign on the same test clips.

For each system: top-1 with a Wilson 95% interval and per-class (macro) accuracy. On the clips both systems
scored: the paired difference with a bootstrap 95% interval (10,000 resamples, seed 0) and an exact McNemar
test (two-sided binomial test on the discordant clips).

Inputs:
  --pocketsign  per-clip CSV of scripts/eval/evaluate_checkpoint.py --predictions (video,label,pred,hit,...)
  --unisign-dir folder with Uni-Sign's test_tmp_pres.txt / test_tmp_refs.txt (scripts/unisign/eval.sh), and
  --unisign-labels the labels.test that Uni-Sign read (to map its clip names back to the video names), or
  --unisign-csv a per-clip CSV with the same columns as --pocketsign (any other system)

    python scripts/eval/paired_stats.py --pocketsign preds_lsp132.csv --unisign-dir eval/ \
        --unisign-labels '${PS_DATA_ROOT}/unisign/LSP-132/labels.test' --out outputs/table3_lsp132.json
"""

import argparse
import csv
import gzip
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def binom_two_sided(k, n):
    """Exact two-sided binomial test p-value for k successes of n at p = 0.5 (= scipy.stats.binomtest)."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return float(min(1.0, sum(q for q in pmf if q <= pmf[k] * (1 + 1e-7))))


def strip_ext(name):
    return os.path.splitext(os.path.basename(name))[0]


def read_csv(path):
    with open(path, newline="") as f:
        return {strip_ext(r["video"]): (r["label"], r["pred"], int(r["hit"])) for r in csv.DictReader(f)}


def read_unisign(outdir, labels_pkl):
    with gzip.open(labels_pkl) as f:
        d = pickle.load(f)
    video = {v["name"]: strip_ext(v["video_path"]).split("_", 1)[1] for v in d.values()}

    def parse(fname, tag):
        out = {}
        for line in open(os.path.join(outdir, fname)):
            if f"{tag}: " in line:
                out[line.split(": ")[1].split(",")[0]] = line.split(f"{tag}: ")[1].strip()
        return out

    pres, refs = parse("test_tmp_pres.txt", "prediction"), parse("test_tmp_refs.txt", "ground-truth")
    return {video[k]: (refs[k], pres[k], int(pres[k] == refs[k])) for k in pres}


def macro(pred):
    by = {}
    for label, _, hit in pred.values():
        by.setdefault(label, []).append(hit)
    return 100 * float(np.mean([np.mean(v) for v in by.values()]))


def summary(pred):
    n = len(pred)
    k = sum(h for *_, h in pred.values())
    lo, hi = wilson(k, n)
    return {"n": n, "correct": k, "top1": 100 * k / n, "wilson95": [lo, hi], "per_class": macro(pred)}


def paired(a, b, n_boot=10000, seed=0):
    keys = sorted(set(a) & set(b))
    ha = np.array([a[k][2] for k in keys])
    hb = np.array([b[k][2] for k in keys])
    rng = np.random.RandomState(seed)
    boots = [(ha[i] - hb[i]).mean() * 100 for i in (rng.randint(0, len(keys), len(keys)) for _ in range(n_boot))]
    b10 = int(((ha == 1) & (hb == 0)).sum())
    b01 = int(((ha == 0) & (hb == 1)).sum())
    return {"n_shared": len(keys), "diff_points": float((ha - hb).mean() * 100),
            "bootstrap95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "won_by_pocketsign": b10, "won_by_other": b01, "mcnemar_exact_p": binom_two_sided(b10, b10 + b01)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pocketsign", required=True)
    p.add_argument("--unisign-dir", default=None)
    p.add_argument("--unisign-labels", default=None)
    p.add_argument("--unisign-csv", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    import _common  # noqa: F401

    from pocketsign.config import expand_path

    ps = read_csv(expand_path(a.pocketsign))
    if a.unisign_csv:
        other = read_csv(expand_path(a.unisign_csv))
    elif a.unisign_dir and a.unisign_labels:
        other = read_unisign(expand_path(a.unisign_dir), expand_path(a.unisign_labels))
    else:
        raise SystemExit("pass --unisign-csv, or --unisign-dir with --unisign-labels")
    r = {"pocketsign": summary(ps), "other": summary(other), "paired": paired(ps, other)}
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
