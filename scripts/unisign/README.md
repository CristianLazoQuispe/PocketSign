# Uni-Sign comparison (Table 3)

Uni-Sign is not redistributed here. Clone it at the commit used in the paper and apply the patch:

```bash
git clone https://github.com/ZechengLi19/Uni-Sign && cd Uni-Sign
git checkout eed438bcb49e30405cd6ccdfcccca330c134e830
git apply /path/to/PocketSign/scripts/unisign/unisign_pocketsign.patch
```

The patch (`config.py`, `fine_tuning.py`) only:

- reads the ISLR corpus from `$POCKETSIGN_UNISIGN_DATA` (and mT5 from `$POCKETSIGN_MT5`) instead of Uni-Sign's WLASL paths;
- logs dev and test metrics every epoch (`dev_*`, `test_*` in `log.txt`);
- with `POCKETSIGN_STOP_EPOCH=N`, stops after N epochs of a longer schedule and saves `rule_checkpoint.pth` at
  the minimum 80-epoch moving average of dev loss (PocketSign's checkpoint rule); it saves only the last epoch's
  full checkpoint otherwise (each is 1.2 GB).

Steps:

1. Inputs: `python scripts/data/make_unisign_inputs.py --clips clips.csv --out-dir '${PS_DATA_ROOT}/unisign/<corpus>'`
   (one RTMPose pose pickle per clip, the same clips and splits as the HDF5 files).
2. Fine-tune: `PROTOCOL=original` (20 epochs, Uni-Sign's recipe) or `PROTOCOL=ours` (2,000-epoch schedule
   stopped at 200, PocketSign's rule):
   `UNISIGN_DIR=... UNISIGN_STAGE1=.../csl_stage1_weight.pth POCKETSIGN_UNISIGN_DATA=... bash scripts/unisign/finetune.sh outputs/unisign/lsp132_s42 42 0`
3. Rules: `python scripts/unisign/checkpoint_rules.py outputs/unisign/lsp132_s42/log.txt`
4. Per-clip predictions: `bash scripts/unisign/eval.sh outputs/unisign/lsp132_s42/rule_checkpoint.pth outputs/unisign/lsp132_s42/eval`
5. Paired comparison with PocketSign (McNemar, bootstrap, Wilson CIs): `scripts/eval/paired_stats.py`.

Seed 42 is Uni-Sign's default and the seed of the runs in the paper; the additional seeds of Table 3 use the
same command with another seed.
