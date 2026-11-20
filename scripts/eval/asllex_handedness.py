"""Section 4.4 / Figures 3-4: does the gate know which signs are two-handed? (ASL-LEX check on WLASL100)

This is the paper's analysis (make_handedness_logit.py of the paper sources), on the released code:

1. Score the WLASL100 test split (258 clips, no augmentation) with a trained PocketSign and record the gate of
   every clip (Eq. 1, `[192]`, one weight per coordinate).
2. Per clip, the RAW mean gate weight of each region (body, left = non-dominant hand, right = dominant hand,
   face; each wrist counted with its hand; not normalised across regions); per sign, the mean over its clips.
3. ASL-LEX 2.0 handedness of each gloss (configs/asllex_wlasl100_handedness.csv; ambiguous glosses excluded:
   84 signs, 43 one-handed / 41 two-handed).
4. Logistic regression of two-handedness on the four region weights (coefficients, p-values, per-SD
   coefficients with 95% CI = Figure 4a); likelihood-ratio test of that model against the non-dominant hand
   alone (chi2, 3 df); the non-dominant hand alone (Figure 4b): class means, AUC (bootstrap 95% CI),
   leave-one-out accuracy of its logistic regression vs always predicting the majority class.
5. Figure 3: CANDY / PAINT. The printed figure labels each sign with its left-hand SHARE (per clip, the
   left-hand mean over the sum of the four region means, averaged over the sign's clips: 0.01 / 0.41), not
   with the raw weight of step 2 (0.01 / 0.73); both are reported.

Paper (checkpoint `interpretability_029b3184` in the model repo): p = 0.005 for the non-dominant hand (>= 0.14
for the others), LR test p = 0.06, means 0.19 / 0.45, AUC 0.91, LOO accuracy 80% vs 51%.

Needs statsmodels and scipy (`pip install statsmodels`).

    python scripts/download_checkpoints.py --run interpretability_029b3184
    python scripts/eval/asllex_handedness.py \
        --run-dir '${PS_OUTPUT_ROOT}/checkpoints/WLASL100/pocketsign/interpretability_029b3184' \
        --out outputs/asllex.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from _common import load_run_model

REPO = Path(__file__).resolve().parents[2]
REGIONS = ("body", "left_hand", "right_hand", "face")
EXAMPLES = ("candy", "paint")  # Figure 3


def auc(score, y):
    t, o = score[y == 1], score[y == 0]
    return float((t[:, None] > o[None]).mean() + 0.5 * (t[:, None] == o[None]).mean())


def collect_gates(model, split, labels, batch_size=32):
    """Gate [N, 192] and label index [N] of every clip of `split`, without augmentation."""
    import torch
    from torch.utils.data import DataLoader

    from pocketsign.data.dataset import SignertDataset
    from pocketsign.data.loader import DataFactory
    from pocketsign.training.args import get_default_args

    args = get_default_args().parse_args([])
    args.model_name, args.num_workers, args.is_right_dominant = "signert", 0, 1
    inv = {v: k for k, v in labels.items()}
    ds = SignertDataset(str(split), transform=None, dict_labels_dataset=labels, inv_dict_labels_dataset=inv,
                        device=torch.device("cpu"), args=args)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=DataFactory(args).collate_fn)
    gates, ys, correct = [], [], 0
    with torch.no_grad():
        for batch in loader:
            x, mask, y = batch[0], batch[1], batch[2]
            gates.append(model.gate(x, mask)[:, 0].numpy())
            correct += int((model(x, mask).argmax(1) == torch.as_tensor(y)).sum())
            ys.append(np.asarray(y))
    y = np.concatenate(ys)
    return np.concatenate(gates), y, correct / len(y)


def per_sign_regions(gates, y, labels, share=False):
    """{gloss: [body, left, right, face]}: region means per clip (raw, or as shares of their sum when `share`),
    averaged over the sign's clips."""
    from pocketsign.keypoints import region_features

    feats = region_features()
    region = np.stack([gates[:, feats[r]].mean(1) for r in REGIONS], 1)  # [N, 4]
    if share:
        region = region / (region.sum(1, keepdims=True) + 1e-12)
    inv = {v: k for k, v in labels.items()}
    return {inv[int(c)]: region[y == c].mean(0) for c in np.unique(y)}


def analyse(X, y, n_boot=5000, seed=0):
    """X: [n, 4] raw region weights per sign (REGIONS order), y: 1 = two-handed. The statistics of Section 4.4."""
    import scipy.stats as st
    import statsmodels.api as sm

    n, x = len(y), X[:, 1]
    Z = (X - X.mean(0)) / X.std(0)
    m4 = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    m4z = sm.Logit(y, sm.add_constant(Z)).fit(disp=0)
    m1 = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
    lr = 2 * (m4.llf - m1.llf)
    loo1, loo4 = np.zeros(n), np.zeros(n)
    for i in range(n):
        k = np.arange(n) != i
        loo1[i] = sm.Logit(y[k], sm.add_constant(x[k])).fit(disp=0).predict(np.array([[1.0, x[i]]]))[0]
        loo4[i] = sm.Logit(y[k], sm.add_constant(X[k])).fit(disp=0).predict(np.r_[1.0, X[i]][None])[0]
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n_boot):
        j = rng.integers(0, n, n)
        if 0 < y[j].sum() < n:
            boot.append(auc(x[j], y[j]))
    ci = m4z.conf_int()
    return {
        "n_signs": n,
        "n_one_handed": int((y == 0).sum()),
        "n_two_handed": int((y == 1).sum()),
        "mean_one_handed": dict(zip(REGIONS, X[y == 0].mean(0).tolist())),
        "mean_two_handed": dict(zip(REGIONS, X[y == 1].mean(0).tolist())),
        "four_region": {
            "coef": dict(zip(REGIONS, m4.params[1:].tolist())),
            "p": dict(zip(REGIONS, m4.pvalues[1:].tolist())),
            "coef_per_sd": dict(zip(REGIONS, m4z.params[1:].tolist())),
            "coef_per_sd_ci95": {r: ci[1 + j].tolist() for j, r in enumerate(REGIONS)},
            "pseudo_r2": float(m4.prsquared),
            "loo_auc": auc(loo4, y),
            "lr_test_vs_null_p": float(m4.llr_pvalue),
        },
        "lr_test_four_region_vs_left_only": {"chi2": float(lr), "df": 3, "p": float(st.chi2.sf(lr, 3))},
        "left_only": {
            "b0": float(m1.params[0]),
            "b1": float(m1.params[1]),
            "p": float(m1.pvalues[1]),
            "pseudo_r2": float(m1.prsquared),
            "p50_at": float(-m1.params[0] / m1.params[1]),
            "auc": auc(x, y),
            "auc_ci95_bootstrap": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "loo_accuracy": float(((loo1 >= 0.5) == y).mean()),
            "majority_accuracy": float(max(y.mean(), 1 - y.mean())),
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="WLASL100 PocketSign run (model.pth + config.json, or a "
                   "training folder with dict_labels_dataset.json)")
    p.add_argument("--split", default="${PS_DATA_ROOT}/pose96/WLASL100/WLASL100_96-Test.hdf5")
    p.add_argument("--labels", default=str(REPO / "configs" / "asllex_wlasl100_handedness.csv"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--trusted", action="store_true", help="allow unpickling a training checkpoint you trust")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    import pandas as pd

    from pocketsign.config import expand_path

    run_dir = expand_path(a.run_dir)
    model, cfg = load_run_model(run_dir, "signert", trusted=a.trusted)
    lab_file = run_dir / "dict_labels_dataset.json"
    if lab_file.is_file():
        labels = json.loads(lab_file.read_text())
    else:  # released config.json: id2label
        labels = {v: int(k) for k, v in cfg["id2label"].items()}
    gates, y, acc = collect_gates(model, expand_path(a.split), labels, a.batch_size)
    signs = per_sign_regions(gates, y, labels)
    per_sign = pd.DataFrame.from_dict(signs, orient="index", columns=REGIONS).rename_axis("gloss").reset_index()
    lex = pd.read_csv(a.labels)[["gloss", "handedness"]]
    d = lex.merge(per_sign, on="gloss")
    d = d[d.handedness.isin(["one-handed", "two-handed"])].reset_index(drop=True)
    yy = (d.handedness == "two-handed").astype(int).values
    result = {"test_clips": int(len(y)), "test_top1": 100 * acc, **analyse(d[list(REGIONS)].values, yy)}
    shares = per_sign_regions(gates, y, labels, share=True)
    result["figure3"] = {
        g: {"left_hand_share": float(shares[g][1]), "raw": dict(zip(REGIONS, map(float, signs[g])))}
        for g in EXAMPLES if g in signs
    }
    print(json.dumps(result, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"result": result, "per_sign": d.to_dict("records")}, indent=1))
    return result


if __name__ == "__main__":
    main()
