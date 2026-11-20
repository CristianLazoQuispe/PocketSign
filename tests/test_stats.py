import json

from checkpoint_rules import early_stop_epoch, readout
from paired_stats import binom_two_sided, paired, wilson


def test_exact_mcnemar_matches_known_values():
    assert abs(binom_two_sided(3, 10) - 0.34375) < 1e-12
    assert abs(binom_two_sided(0, 5) - 0.0625) < 1e-12
    assert binom_two_sided(0, 0) == 1.0


def test_wilson_interval():
    lo, hi = wilson(81, 100)
    assert 72 < lo < 81 < hi < 88


def test_paired_counts():
    a = {"v1": ("x", "x", 1), "v2": ("y", "y", 1), "v3": ("z", "q", 0)}
    b = {"v1": ("x", "q", 0), "v2": ("y", "y", 1), "v3": ("z", "q", 0)}
    r = paired(a, b, n_boot=200)
    assert r["n_shared"] == 3 and r["won_by_pocketsign"] == 1 and r["won_by_other"] == 0


def test_unisign_checkpoint_rules(tmp_path):
    epochs = [{"epoch": i, "dev_loss": 1.0 / (i + 1), "dev_top1_acc_pi": min(50 + i, 90),
               "test_top1_acc_pi": 40 + i % 7} for i in range(200)]
    r = readout(epochs)
    assert r["paper_rule_min_80ep_ma_dev_loss"]["epoch"] == 199
    assert r["best_dev_acc"]["epoch"] == 40
    # dev accuracy plateaus at epoch 40; its 80-epoch MA keeps rising until epoch 119, then 50 epochs of patience
    assert early_stop_epoch(epochs, patience=50) == 169
    (tmp_path / "log.txt").write_text("\n".join(json.dumps(e) for e in epochs))
