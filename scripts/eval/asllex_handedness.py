"""Section 4.2.3 / Figure 4: does the gate know which signs are two-handed? (ASL-LEX check on WLASL100)

1. Score the WLASL100 test split with a trained PocketSign and record the gate of every clip (Eq. 1).
2. Per clip, the mean gate weight of each region (body, left hand, right hand, face; each wrist counted with
   its hand); per sign, the mean over its test clips.
3. ASL-LEX handedness of each gloss (configs/asllex_wlasl100_handedness.csv; ambiguous glosses excluded;
   the paper keeps 84 signs, 43 one-handed / 41 two-handed).
4. Logistic regression of two-handedness on the four region weights (likelihood-ratio test against the
   intercept-only model), leave-one-out AUC of that model, AUC of the left-hand share alone, and leave-one-out
   accuracy of a threshold on the left-hand share.

Needs statsmodels for the regression p-values (`pip install statsmodels`).

    python scripts/eval/asllex_handedness.py --run-dir <WLASL100 run> \
        --split '${PS_DATA_ROOT}/pose96/WLASL100/WLASL100_96-Test.hdf5' --out outputs/asllex.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from _common import load_run_model

REPO = Path(__file__).resolve().parents[2]
REGIONS = ("body", "left_hand", "right_hand", "face")


def auc(score, y):
    t, o = score[y == 1], score[y == 0]
    return float((t[:, None] > o[None]).mean() + 0.5 * (t[:, None] == o[None]).mean())


def collect_gates(model, split, labels, batch_size=32):
    """Gate [N, 192] and label index [N] of every clip of `split`, through the evaluation data path."""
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
    gates, ys = [], []
    with torch.no_grad():
        for batch in loader:
            x, mask, y = batch[0], batch[1], batch[2]
            gates.append(model.gate(x, mask)[:, 0].numpy())
            ys.append(np.asarray(y))
    return np.concatenate(gates), np.concatenate(ys)


def analyse(table):
    """`table`: rows with region weights per sign and `two_handed` 0/1. Returns the statistics of the paper."""
    import statsmodels.api as sm

    X = np.array([[r[k] for k in REGIONS] for r in table])
    y = np.array([r["two_handed"] for r in table])
    share = X[:, 1] / X.sum(1)
    n = len(y)
    full = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    p_loo, rule = np.zeros(n), np.zeros(n, int)
    for i in range(n):
        k = np.arange(n) != i
        m = sm.Logit(y[k], sm.add_constant(X[k])).fit(disp=0)
        p_loo[i] = m.predict(np.r_[1.0, X[i]][None])[0]
        xs, ys = share[k], y[k]
        best = max(np.unique(xs), key=lambda t: ((xs >= t) == ys).mean())
        rule[i] = int(share[i] >= best)
    return {
        "n_signs": n,
        "n_one_handed": int((y == 0).sum()),
        "n_two_handed": int((y == 1).sum()),
        "logit_4_regions_lr_test_p": float(full.llr_pvalue),
        "logit_4_regions_coef": dict(zip(("const",) + REGIONS, map(float, full.params))),
        "logit_4_regions_coef_p": dict(zip(("const",) + REGIONS, map(float, full.pvalues))),
        "logit_4_regions_loo_auc": auc(p_loo, y),
        "left_hand_share_auc": auc(share, y),
        "left_hand_share_threshold_loo_accuracy": float((rule == y).mean()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--labels", default=str(REPO / "configs" / "asllex_wlasl100_handedness.csv"))
    p.add_argument("--trusted", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    import pandas as pd

    from pocketsign.config import expand_path
    from pocketsign.keypoints import region_features

    run_dir = expand_path(a.run_dir)
    model, _ = load_run_model(run_dir, "signert", trusted=a.trusted)
    labels = json.loads((run_dir / "dict_labels_dataset.json").read_text())
    gates, y = collect_gates(model, expand_path(a.split), labels)
    feats = region_features()
    region = np.stack([gates[:, feats[r]].mean(1) for r in REGIONS], 1)  # [N, 4]
    inv = {v: k for k, v in labels.items()}
    per_sign = pd.DataFrame(region, columns=REGIONS).assign(gloss=[inv[int(c)] for c in y]).groupby("gloss").mean()
    lex = pd.read_csv(a.labels)
    lex = lex[lex.handedness.isin(["one-handed", "two-handed"])]
    d = lex.merge(per_sign, left_on="gloss", right_index=True)
    table = [dict(r, two_handed=int(r["handedness"] == "two-handed")) for r in d.to_dict("records")]
    result = analyse(table)
    print(json.dumps(result, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"result": result, "per_sign": d.to_dict("records")}, indent=1))


if __name__ == "__main__":
    main()
