"""Command-line flags of the training script (the paper's `Src/signert/training/utils/parameters.py`).

Flag names and defaults are the original ones, so every command of the paper's run scripts works
unchanged, with three exceptions: the keypoint CSVs default to the copies shipped in the package,
`--use_wandb` and `--draw_points` default to 0 (the release has no Weights & Biases logging or GIF
rendering; every paper run passed 0), and `--init_from` (from the Pocket-sign extension) is included.
The flags that matter for the paper are set explicitly by `scripts/train/*.sh`.
"""

import argparse

from ..config import CONNECTIONS_96_CSV, POINTS_96_CSV


def str2bool(value):
    """`--save_checkpoints=0` / `False` / `no` -> False. (The original `type=bool` made every value True.)"""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "t"):
        return True
    if text in ("0", "false", "no", "n", "f", ""):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean (1/0, true/false), got {value!r}")


def get_default_args():
    parser = argparse.ArgumentParser(add_help=False)

    # ========== General ==========
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="wlasl100_t3s3mixup",
        help="Unique name for the experiment. Used for logging and saving outputs.",
    )
    parser.add_argument(
        "--tag_wandb",
        type=str,
        default="",
        help="Unused; accepted so the paper's commands parse (it is part of the run-folder hash).",
    )
    parser.add_argument(
        "--models_random_name",
        type=str,
        default="",
        help="Optional random suffix for saved model files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=379,
        help="Random seed for reproducibility across runs.",
    )
    parser.add_argument(
        "--use_wandb",
        type=int,
        default=0,
        help="Not supported in this release (kept so the paper's commands parse); must be 0.",
    )

    # ========== Data ==========
    parser.add_argument(
        "--connections_ref",
        type=str,
        default=str(CONNECTIONS_96_CSV),
        help="Skeleton connections CSV of the original GIF drawing. Unused; accepted so the paper's commands "
             "parse (it is part of the run-folder hash).",
    )
    parser.add_argument(
        "--landmarks_ref",
        type=str,
        default=str(POINTS_96_CSV),
        help=(
            "Keypoint reference CSV (Section/Key/Index/SymmetricIndex). Selects the keypoint set; "
            "d_model (--hidden_dim) must equal 2x the number of rows."
        ),
    )
    parser.add_argument(
        "--path_points",
        type=str,
        default=str(POINTS_96_CSV),
        help="Unused; accepted so the paper's commands parse (it is part of the run-folder hash).",
    )
    parser.add_argument(
        "--training_set_path",
        type=str,
        default="",
        help="Path to the HDF5 file containing the training dataset (${PS_DATA_ROOT} is expanded).",
    )
    parser.add_argument(
        "--testing_set_path",
        type=str,
        default="",
        help="Path to the HDF5 file containing the test dataset.",
    )
    parser.add_argument(
        "--validation_set_path",
        type=str,
        default="",
        help="Path to the HDF5 file containing the validation dataset.",
    )
    parser.add_argument(
        "--experimental_train_split",
        type=float,
        default=None,
        help="Unused; accepted so the paper's commands parse (it is part of the run-folder hash).",
    )

    # ========== Model ==========
    parser.add_argument(
        "--bucket_by_length",
        type=int,
        default=0,
        help=(
            "1 batches training clips of similar length together, so a batch is "
            "not padded up to its single longest clip. Speed and batch "
            "composition only; correctness comes from masked_mean()."
        ),
    )
    parser.add_argument(
        "--bucket_pool_batches",
        type=int,
        default=50,
        help="Pool size, in batches, that --bucket_by_length sorts within.",
    )
    parser.add_argument(
        "--legacy_pad_pooling",
        type=int,
        default=0,
        help=(
            "1 reproduces the pre-fix behaviour, where the keypoint gate and the "
            "mean-pooling readout averaged padded frames along with real ones, "
            "making a clip's prediction depend on its batch. Only needed to "
            "reproduce checkpoints trained before the fix."
        ),
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="base",
        help="signert (= PocketSign; 'base' is an alias), cls_only_pos, encoder_only_pos, "
             "encoder_only_pos_attmap, spoter, silt, gcn_bert, pose_tgcn.",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=38,
        help="Number of output classes (glosses) for classification.",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.3, help="Dropout rate applied in the model."
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=192,
        help="Hidden dimension size (typically 2 x number of keypoints).",
    )
    parser.add_argument(
        "--num_heads",
        type=int,
        default=4,
        help="Number of attention heads in transformer layers.",
    )
    parser.add_argument(
        "--num_layers_1",
        type=int,
        default=3,
        help="Number of encoder layers in the model.",
    )
    parser.add_argument(
        "--num_layers_2",
        type=int,
        default=3,
        help="Number of decoder layers in the model.",
    )
    parser.add_argument(
        "--dim_feedforward_encoder",
        type=int,
        default=64,
        help="Feedforward dimension in the encoder layers.",
    )
    parser.add_argument(
        "--dim_feedforward_decoder",
        type=int,
        default=64,
        help="Feedforward dimension in the decoder layers.",
    )
    parser.add_argument(
        "--clip_grad_max_norm",
        type=float,
        default=0.5,
        help="Maximum norm for gradient clipping during training.",
    )

    # ========== Training ==========
    parser.add_argument(
        "--epochs",
        type=int,
        default=20000,
        help="Total number of training epochs to run.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Initial learning rate for the optimizer.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Number of samples per training batch.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of worker processes for data loading.",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=200,
        help="Number of epochs with no improvement before early stopping.",
    )
    parser.add_argument(
        "--max_acc_difference",
        type=float,
        default=0.35,
        help="Unused; accepted so the paper's commands parse (it is part of the run-folder hash).",
    )
    parser.add_argument(
        "--resume",
        type=int,
        default=1,
        help="Resume training from the last checkpoint if available (1: yes, 0: no).",
    )
    parser.add_argument(
        "--init_from",
        type=str,
        default="",
        help="Checkpoint whose weights (all but the classifier head linear_class.*) initialise the model.",
    )
    parser.add_argument(
        "--script_run_model",
        type=str,
        default="",
        help="Set by the training code to the model class name; any value given is overwritten.",
    )

    # ========== Optimization & Scheduler ==========
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        help="Optimizer to use (e.g., adam, adamw, sgd).",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="L2 regularization factor (weight decay).",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        help="Type of learning rate scheduler (e.g., cosine, steplr, plateu).",
    )
    parser.add_argument(
        "--scheduler_patience",
        type=int,
        default=50,
        help="Patience for ReduceLROnPlateau scheduler.",
    )
    parser.add_argument(
        "--scheduler_factor",
        type=float,
        default=0.99,
        help="Multiplicative factor for learning rate reduction.",
    )

    # ========== Loss ==========
    parser.add_argument(
        "--loss_weighted_factor",
        type=int,
        default=2,
        help="Exponent for scaling class weights in the loss function.",
    )
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0.2,
        help="Label smoothing factor for classification loss.",
    )

    # ========== Checkpoints & Visualization ==========
    parser.add_argument(
        "--save_checkpoints",
        type=str2bool,
        default=True,
        help="Save model checkpoints during training (1/0). Without them there is no test evaluation.",
    )
    parser.add_argument(
        "--draw_points",
        type=int,
        default=0,
        help="Not supported in this release (kept so the paper's commands parse); must be 0.",
    )
    parser.add_argument(
        "--draw_points_epoch",
        type=int,
        default=1990,
        help="Unused; accepted so the paper's commands parse (it is part of the run-folder hash).",
    )

    # ========== Augmentations ==========
    parser.add_argument(
        "--train_augmentation",
        type=int,
        default=0,
        help="Enable data augmentation during training (1: yes, 0: no).",
    )
    parser.add_argument(
        "--val_augmentation",
        type=int,
        default=0,
        help="Enable data augmentation during validation (1: yes, 0: no).",
    )
    parser.add_argument(
        "--test_augmentation",
        type=int,
        default=0,
        help="Enable data augmentation during testing (1: yes, 0: no).",
    )
    parser.add_argument(
        "--n_spatial_aug",
        type=int,
        default=0,
        help="Number of spatial augmentations to apply.",
    )
    parser.add_argument(
        "--n_temporal_aug",
        type=int,
        default=0,
        help="Number of temporal augmentations to apply.",
    )
    parser.add_argument(
        "--is_right_dominant",
        type=int,
        default=0,
        help="Assume a right-dominant signer: disables horizontal flip and "
             "enables the random region drop (1: yes, 0: no).",
    )
    parser.add_argument(
        "--use_region_drop",
        type=int,
        default=1,
        help="Random region-drop augmentation, weighted [1,2,0,1] over "
             "[pose, left_hand, right_hand, face]. Only active when "
             "is_right_dominant=1. Set to 0 to keep flip disabled while "
             "removing the drop -- the control condition for any study of "
             "per-articulator attention, since the drop never removes the "
             "right hand and so biases articulator importance by construction.",
    )
    parser.add_argument(
        "--gate_mode",
        type=str,
        default="mlp",
        help="signert gate: 'mlp' (per-clip, the paper) or 'static' (one learned "
             "vector shared by all clips, SiLT-style control).",
    )
    parser.add_argument(
        "--use_flip",
        type=int,
        default=1,
        help="Horizontal-flip augmentation (1: yes, 0: no). Setting 0 removes "
             "only the flip: a no-op takes its slot in the spatial pool so every "
             "other transform keeps its draw rate, and region drop is untouched. "
             "Ignored when is_right_dominant=1, which already disables flip.",
    )
    # ========== Filters ==========
    parser.add_argument(
        "--use_filter_hands",
        type=int,
        default=1,
        help="Enable filtering of frames based on hand detection (1: yes, 0: no).",
    )
    parser.add_argument(
        "--use_filter_zeros",
        type=int,
        default=1,
        help="Filter out frames with invalid (zero) keypoints (1: yes, 0: no).",
    )
    parser.add_argument(
        "--use_filter_mov",
        type=int,
        default=1,
        help="Enable motion-based filtering of frames (1: yes, 0: no).",
    )
    parser.add_argument(
        "--zero_threshold",
        type=float,
        default=0.75,
        help="Threshold for filtering frames with zero keypoints.",
    )
    parser.add_argument(
        "--mov_threshold",
        type=float,
        default=0.0005,
        help="Motion threshold for filtering frames.",
    )
    parser.add_argument(
        "--hand_threshold",
        type=float,
        default=0.25,
        help="Minimum hand confidence threshold for filtering.",
    )

    # ========== Sweep Experiments ==========
    parser.add_argument(
        "--sweep",
        type=int,
        default=0,
        help="Unused; accepted so the paper's commands parse (it is part of the run-folder hash).",
    )

    # ========== Noise ==========
    parser.add_argument(
        "--gaussian_mean",
        type=float,
        default=0.0,
        help="Mean of Gaussian noise for data augmentation.",
    )
    parser.add_argument(
        "--gaussian_std",
        type=float,
        default=0.001,
        help="Standard deviation of Gaussian noise for data augmentation.",
    )

    # ========== Mixup ==========
    parser.add_argument(
        "--use_mixup",
        type=int,
        default=0,
        help="Enable mixup data augmentation (1: yes, 0: no).",
    )
    parser.add_argument(
        "--mixup_alpha",
        type=float,
        default=0.1,
        help="Alpha parameter for mixup augmentation.",
    )

    return parser
