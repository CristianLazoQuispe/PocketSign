"""Train one model: the command-line equivalent of the paper's `train.py`.

Every flag of the original is accepted with its original name and default (see
`src/pocketsign/training/args.py`), so the commands in `scripts/train/*.sh` are the paper's commands.
Outputs go to `$PS_OUTPUT_ROOT` (default `<repo>/outputs`):

    checkpoints/<experiment_name>/<train split stem>/<run hash>-<arch>/
        checkpoint_best_loss_model_meanw.pth   the reported checkpoint (min 80-epoch MA of val loss)
        checkpoint_model.pth                   the last epoch
        final_metrics.json                     test_loss_Per-Inst Top-1 is the paper's top-1
        config.json, dict_labels_dataset.json, inv_dict_labels_dataset.json, df_merged_*.csv
    logs/<experiment_name>.log

Example (PocketSign on LSP-132, Table 2 recipe; see scripts/train/common.sh for the full flag set):

    python scripts/train.py --experiment_name=lsp132_pocketsign_s381 --model_name=signert \
        --training_set_path='${PS_DATA_ROOT}/pose96/LSP-132/combined132-96-Train.hdf5' ... --seed=381
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pocketsign.training.args import get_default_args  # noqa: E402
from pocketsign.training.trainer import train  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser("train", parents=[get_default_args()], description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default=None, help="override $PS_OUTPUT_ROOT for this run")
    args = parser.parse_args(argv)
    results_dir = args.results_dir
    del args.results_dir  # not part of the run hash, as in the original
    folder = train(args, results_dir=results_dir)
    print("Training finished:", folder)


if __name__ == "__main__":
    main()
