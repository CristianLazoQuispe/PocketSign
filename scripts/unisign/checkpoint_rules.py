"""Read a Uni-Sign run's log.txt under the checkpoint rules compared in Table 3.

Uni-Sign (with unisign_pocketsign.patch) logs one JSON line per epoch with dev_* and test_* metrics. This
replays, on that log:
  * PocketSign's rule: the epoch with the minimum 80-epoch moving average of dev loss (the reported one);
  * single-epoch minimum dev loss; best dev accuracy (Uni-Sign's own saved checkpoint); the last epoch;
  * PocketSign's early stopping (80-epoch moving average of dev accuracy, patience 800): where it would fire.

    python scripts/unisign/checkpoint_rules.py <output_dir>/log.txt [--out rules.json]
"""

import argparse
import json
from collections import deque

WINDOW, PATIENCE = 80, 800


def read_log(path):
    with open(path) as f:
        return [json.loads(line) for line in f if '"epoch"' in line]


def early_stop_epoch(epochs, window=WINDOW, patience=PATIENCE):
    """Index of the epoch where PocketSign's early stopping fires, or None."""
    acc, best, wait = deque(maxlen=window), -1.0, 0
    for i, x in enumerate(epochs):
        acc.append(x["dev_top1_acc_pi"])
        ma = sum(acc) / len(acc)
        if ma > best:
            best, wait = ma, 0
        else:
            wait += 1
        if wait >= patience:
            return i
    return None


def readout(epochs, window=WINDOW):
    loss, ma = deque(maxlen=window), []
    for x in epochs:
        loss.append(x["dev_loss"])
        ma.append(sum(loss) / len(loss))

    def pick(i, rule):
        x = epochs[i]
        return {"epoch": x["epoch"], "rule": rule, "test_top1": x["test_top1_acc_pi"],
                "test_top1_per_class": x.get("test_top1_acc_pc"), "dev_loss": x["dev_loss"],
                "dev_top1": x["dev_top1_acc_pi"]}

    n = range(len(epochs))
    return {
        "paper_rule_min_80ep_ma_dev_loss": pick(min(n, key=lambda i: ma[i]), "min 80-epoch MA of dev loss"),
        "single_epoch_min_dev_loss": pick(min(n, key=lambda i: epochs[i]["dev_loss"]), "min dev loss"),
        "best_dev_acc": pick(max(n, key=lambda i: epochs[i]["dev_top1_acc_pi"]), "best dev accuracy"),
        "last_epoch": pick(len(epochs) - 1, "last epoch"),
        "epochs_run": len(epochs),
        "early_stop_fires_at": early_stop_epoch(epochs),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    r = readout(read_log(a.log))
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)


if __name__ == "__main__":
    main()
