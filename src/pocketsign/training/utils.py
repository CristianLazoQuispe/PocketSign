"""Seeding, the 80-epoch moving average, checkpoint save/resume and run naming.

From the paper's `Src/signert/training/utils/utils.py`, behaviour unchanged; the Weights & Biases code
and unused helpers were removed.
"""

import hashlib
import logging
import os
import random
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import torch


def get_trainable_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = trainable_params / total_params
    print("#" * 10)
    print(f"Total Parameters           : {total_params}")
    print(f"Trainable Parameters       : {trainable_params}")
    print(f"Trainable Parameters Ratio : {ratio:.4f}")
    print("#" * 10)
    return total_params, trainable_params, ratio


def save_model(
    slr_model,
    slr_optimizer,
    slr_scheduler,
    epoch,
    train_loss,
    current_lr,
    current_weight_decay,
    top_val_acc,
    args,
    top_val_acc_meanw,
    top_val_loss_meanw,
    no_improve_epochs,
    train_metric,
    val_metric,
    val_loss_metric,
    checkpoint_path,
):
    checkpoint_dict = {
        "epoch": epoch,
        "model_state_dict": slr_model.state_dict(),
        "optimizer_state_dict": slr_optimizer.state_dict(),
        "loss": train_loss,
        "current_lr": current_lr,
        "slr_scheduler_state_dict": slr_scheduler.state_dict(),
        "current_weight_decay": current_weight_decay,
        "top_val_acc": top_val_acc,
        "top_val_acc_meanw": top_val_acc_meanw,
        "top_val_loss_meanw": top_val_loss_meanw,
        "no_improve_epochs": no_improve_epochs,
        "train_metric": train_metric,
        "val_metric": val_metric,
        "val_loss_metric": val_loss_metric,
    }
    torch.save(checkpoint_dict, checkpoint_path)
    logging.info(f"Checkpoint saved to: {checkpoint_path}")


def resume_models(slr_model, slr_optimizer, slr_scheduler, model_save_folder_path, device):
    try:
        path_model = model_save_folder_path + "/checkpoint_model.pth"
        print("RESUME MODEL 1: Load weights from", path_model)
        checkpoint = torch.load(path_model, map_location=device, weights_only=False)
    except BaseException:
        print(traceback.format_exc())
        path_model = model_save_folder_path + "/checkpoint_best_model.pth"
        print("RESUME MODEL 2: Load weights from", path_model)
        checkpoint = torch.load(path_model, map_location=device, weights_only=False)
    print("epoch   :", checkpoint["epoch"])
    slr_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    slr_model.to(device)
    print("RESUME MODEL : Load optimizer")
    try:
        slr_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    except BaseException:
        print("ERROR : slr_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])")
    try:
        slr_scheduler.load_state_dict(checkpoint["slr_scheduler_state_dict"])
    except BaseException:
        print("ERROR: slr_scheduler.load_state_dict(checkpoint['slr_scheduler_state_dict'])")

    # Keep the optimizer state on the model's device.
    device = next(slr_model.parameters()).device
    for state in slr_optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
    return slr_model, slr_optimizer, slr_scheduler, checkpoint


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    g = torch.Generator()
    g.manual_seed(args.seed)
    return g


class MetricCustom:
    """Sliding-window mean: `MetricCustom(80)` is the 80-epoch moving average behind checkpoint selection."""

    def __init__(self, window_size):
        self.window_size = window_size
        self.values = deque(maxlen=window_size)

    def update(self, value):
        self.values.append(value)
        return self.get()

    def get(self):
        if len(self.values) > 0:
            return sum(self.values) / len(self.values)
        return 0.0


def split_stem(path):
    """`WLASL100_96-Train` for `.../WLASL100_96-Train.hdf5`: the per-corpus folder of a run."""
    return str(path).split("/")[-1].split(".")[0]


def create_directories(args, PATH_RESULTS="Results/"):
    """`<results>/checkpoints/<experiment>/<train split stem>/<run hash>/` and `<results>/logs/`."""
    folder = Path(PATH_RESULTS) / "checkpoints" / args.experiment_name / split_stem(args.training_set_path)
    folder = folder / args.models_random_name
    folder.mkdir(parents=True, exist_ok=True)
    (Path(PATH_RESULTS) / "logs").mkdir(parents=True, exist_ok=True)
    return str(folder)


# Arguments normalised before hashing, so relaunching a run with another epoch budget, patience or
# logging setting resumes the same folder instead of forking a new one.
_HASH_OVERRIDES = {
    "early_stopping_patience": 1000,
    "scheduler_patience": 50,
    "epochs": 20000,
    "device": 0,
    "draw_points": 0,
    "draw_points_epoch": 200,
    "tag_wandb": "wandb",
}


def get_random_name(args):
    """Deterministic run folder name: md5 of the argument set (first 8 hex) + architecture suffix."""
    if args.models_random_name == "":
        key_parts = []
        for k, v in vars(args).items():
            v = _HASH_OVERRIDES.get(k, v)
            if k == "use_mixup" and v == 0:
                continue
            if k == "resume":
                continue
            key_parts.append(f"{k}_{v}")
        args.models_random_name = hashlib.md5("".join(key_parts).encode()).hexdigest()[:8]
        print(args.models_random_name)

    args.models_random_name += (
        f"-{args.hidden_dim}-{args.num_heads}-{args.num_layers_1}"
        f"-{args.num_layers_2}-{args.dim_feedforward_encoder}-{args.dim_feedforward_decoder}"
    )
    return args
