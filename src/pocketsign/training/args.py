"""Command-line flags of the training script. The paper's recipe is set explicitly by `scripts/train/*.sh`."""

import argparse

from ..config import POINTS_96_CSV


def str2bool(value):
    """Parse 1/0, true/false, yes/no as a boolean."""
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

    # General
    parser.add_argument("--experiment_name", type=str, default="wlasl100_t3s3mixup",
                        help="Experiment name: first level of the run folder and name of the log file.")
    parser.add_argument("--models_random_name", type=str, default="",
                        help="Run folder name; empty = hash of the flags.")
    parser.add_argument("--seed", type=int, default=379, help="Random seed.")
    parser.add_argument("--use_wandb", type=int, default=0, help="W&B logging is not supported; must be 0.")

    # Data
    parser.add_argument("--landmarks_ref", type=str, default=str(POINTS_96_CSV),
                        help="Keypoint CSV (Section/Key/Index/SymmetricIndex); --hidden_dim must be 2x its rows.")
    parser.add_argument("--training_set_path", type=str, default="",
                        help="Training HDF5 (${PS_DATA_ROOT} is expanded).")
    parser.add_argument("--testing_set_path", type=str, default="", help="Test HDF5.")
    parser.add_argument("--validation_set_path", type=str, default="", help="Validation HDF5.")

    # Model
    parser.add_argument("--bucket_by_length", type=int, default=0,
                        help="1 batches training clips of similar length together (less padding, faster).")
    parser.add_argument("--bucket_pool_batches", type=int, default=50,
                        help="Pool size, in batches, that --bucket_by_length sorts within.")
    parser.add_argument("--legacy_pad_pooling", type=int, default=0,
                        help="1 makes the gate and mean-pooling readout also average padded frames; needed to "
                             "evaluate the legacy_* checkpoints.")
    parser.add_argument("--model_name", type=str, default="base",
                        help="signert (= PocketSign; 'base' is an alias), cls_only_pos, encoder_only_pos, "
                             "encoder_only_pos_attmap, spoter, silt, gcn_bert, pose_tgcn.")
    parser.add_argument("--num_classes", type=int, default=38, help="Number of classes (glosses).")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate in the model.")
    parser.add_argument("--hidden_dim", type=int, default=192, help="Model width (2 x number of keypoints).")
    parser.add_argument("--num_heads", type=int, default=4, help="Attention heads.")
    parser.add_argument("--num_layers_1", type=int, default=3, help="Encoder layers.")
    parser.add_argument("--num_layers_2", type=int, default=3, help="Decoder layers (SPOTER*, SiLT*).")
    parser.add_argument("--dim_feedforward_encoder", type=int, default=64, help="Encoder feed-forward size.")
    parser.add_argument("--dim_feedforward_decoder", type=int, default=64,
                        help="Decoder feed-forward size (SPOTER*, SiLT*).")
    parser.add_argument("--clip_grad_max_norm", type=float, default=0.5, help="Gradient clipping norm.")
    parser.add_argument("--gate_mode", type=str, default="mlp",
                        help="PocketSign gate: 'mlp' (per-clip, the paper) or 'static' (one learned vector shared "
                             "by all clips, Section 4.2.2 control).")

    # Training
    parser.add_argument("--epochs", type=int, default=20000, help="Epoch budget (also the cosine schedule length).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    parser.add_argument("--num_workers", type=int, default=4, help="Data-loading worker processes.")
    parser.add_argument("--early_stopping_patience", type=int, default=200,
                        help="Epochs without improvement of the moving-average validation accuracy before stopping.")
    parser.add_argument("--resume", type=int, default=1, help="1 resumes from the run folder's last checkpoint.")
    parser.add_argument("--init_from", type=str, default="",
                        help="Checkpoint whose weights (all but the head linear_class.*) initialise the model.")

    # Optimisation (AdamW, cosine schedule down to 1e-6 over --epochs)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw"], help="Optimiser.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay.")

    # Loss
    parser.add_argument("--loss_weighted_factor", type=int, default=2,
                        help="Exponent of the class weights of the loss (0 = unweighted).")
    parser.add_argument("--label_smoothing", type=float, default=0.2, help="Label smoothing.")

    # Checkpoints
    parser.add_argument("--save_checkpoints", type=str2bool, default=True,
                        help="Save checkpoints (1/0). Without them there is no test evaluation.")
    parser.add_argument("--draw_points", type=int, default=0, help="GIF rendering is not supported; must be 0.")

    # Augmentation
    parser.add_argument("--train_augmentation", type=int, default=0, help="Augment the training split (1/0).")
    parser.add_argument("--val_augmentation", type=int, default=0, help="Augment the validation split (1/0).")
    parser.add_argument("--test_augmentation", type=int, default=0, help="Augment the test split (1/0).")
    parser.add_argument("--n_spatial_aug", type=int, default=0, help="Spatial transforms drawn per clip.")
    parser.add_argument("--n_temporal_aug", type=int, default=0, help="Temporal transforms drawn per clip.")
    parser.add_argument("--is_right_dominant", type=int, default=0,
                        help="1 assumes a right-dominant signer: no horizontal flip, random non-dominant region "
                             "drop.")
    parser.add_argument("--use_region_drop", type=int, default=1,
                        help="0 removes the random region drop (weighted [1,2,0,1] over pose, left hand, right "
                             "hand, face) from every augmentation path.")
    parser.add_argument("--use_flip", type=int, default=1,
                        help="0 removes the horizontal flip; an identity keeps its slot so the other spatial "
                             "transforms keep their draw rate. Ignored when --is_right_dominant=1.")

    # Frame filters
    parser.add_argument("--use_filter_hands", type=int, default=1, help="Drop frames with no visible hand (1/0).")
    parser.add_argument("--use_filter_zeros", type=int, default=1,
                        help="Drop frames with mostly zero keypoints (1/0).")
    parser.add_argument("--use_filter_mov", type=int, default=1, help="Drop near-static frames (1/0).")
    parser.add_argument("--zero_threshold", type=float, default=0.75, help="Zero-keypoint ratio threshold.")
    parser.add_argument("--mov_threshold", type=float, default=0.0005, help="Motion threshold.")
    parser.add_argument("--hand_threshold", type=float, default=0.25, help="Hand visibility threshold.")

    # Noise
    parser.add_argument("--gaussian_mean", type=float, default=0.0, help="Mean of the Gaussian coordinate noise.")
    parser.add_argument("--gaussian_std", type=float, default=0.001, help="Std of the Gaussian coordinate noise.")

    # Mixup
    parser.add_argument("--use_mixup", type=int, default=0, help="Mixup (1/0), from epoch 10 on 30% of batches.")
    parser.add_argument("--mixup_alpha", type=float, default=0.1, help="Mixup Beta(alpha, alpha) parameter.")

    return parser
