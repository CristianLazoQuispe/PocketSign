"""The training run (the paper's `train.py`), behaviour unchanged.

Per epoch: train, validate, update the 80-epoch moving averages of training accuracy, validation accuracy
and validation loss. Early stopping: when the moving average of validation accuracy has not improved for
`--early_stopping_patience` epochs (800 in the paper). Checkpoint: `checkpoint_best_loss_model_meanw.pth`
is rewritten whenever the moving average of validation loss reaches a new minimum; `checkpoint_model.pth`
holds the last epoch. After training, the selected checkpoint is scored on the test split and every metric
is written to `final_metrics.json` (test top-1 = `test_loss_Per-Inst Top-1`).

Removed from the original: Weights & Biases logging, GIF rendering (`--draw_points`), the temporal
direction probes (TDS / CSIS, used by another paper; they never changed the accuracy computed here).
"""

import gc
import logging
import os
import time

import numpy as np
import pandas as pd
import torch

from ..config import expand_path, output_root
from ..data import hdf5 as data_utils
from ..data.loader import DataFactory
from ..models import build_model_from_args
from . import builders, utils
from .evaluate import compute_accuracies_paper, evaluate, get_df_stats
from .train_loop import train_epoch

BEST_CHECKPOINT = "checkpoint_best_loss_model_meanw.pth"
LAST_CHECKPOINT = "checkpoint_model.pth"
MA_WINDOW = 80


def _torch_settings():
    # As in the paper's train.py: math SDP kernels only, cuDNN autotuning on (set_seed then forces
    # deterministic cuDNN algorithms).
    if torch.cuda.is_available():
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark = True


def _expand_paths(args):
    for name in ("training_set_path", "validation_set_path", "testing_set_path", "init_from"):
        value = getattr(args, name, "")
        if value:
            setattr(args, name, str(expand_path(value)))
    return args


def run_test_evaluation(checkpoint_name, prefix, model_save_folder_path, device, args, eval_loader, eval_set,
                        df_merged, criterion, epoch, log_values):
    """Score `checkpoint_name` of the run folder on `eval_loader`; adds `<prefix>_*` metrics to `log_values`."""
    model, _ = build_model_from_args(args)
    checkpoint = torch.load(os.path.join(model_save_folder_path, checkpoint_name), map_location=device,
                            weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()

    test_acc, test_loss, test_acc_top5, test_stats, _, _ = evaluate(
        [model], eval_loader, criterion, device, epoch=epoch, args=args, prefix=prefix
    )
    df_test_stats = get_df_stats(eval_set, test_stats, args.num_classes)
    log_paper_test = compute_accuracies_paper(df_test_stats, f"{prefix}_")
    df_test_stats = df_test_stats.add_prefix(f"{prefix}_")
    log_values_test = {f"{prefix}_acc": test_acc, f"{prefix}_loss": test_loss, f"{prefix}_top5_acc": test_acc_top5}
    if df_merged is not None:
        df_merged_test = pd.merge(df_merged, df_test_stats, how="inner", left_on="gloss",
                                  right_on=f"{prefix}_gloss")
        df_merged_test.drop(f"{prefix}_gloss", axis=1, inplace=True)
        df_merged_test.to_csv(os.path.join(model_save_folder_path, f"df_merged_best_{prefix}.csv"), index=False)
    log_values_test.update(log_paper_test)
    log_values.update(log_values_test)
    return log_values


def train(args, results_dir=None):
    """Train one model as described by `args` (see `pocketsign.training.args`). Returns the run folder."""
    if getattr(args, "use_wandb", 0) or getattr(args, "draw_points", 0):
        raise ValueError("--use_wandb and --draw_points are not supported in this release; pass 0")
    if not getattr(args, "validation_set_path", ""):
        raise ValueError("--validation_set_path is required: early stopping and checkpoint selection use it")
    _torch_settings()
    args = _expand_paths(args)
    PATH_RESULTS = str(results_dir or output_root()) + "/"

    g = utils.set_seed(args)
    top_val_acc, top_val_acc_meanw = 0, 0
    top_val_loss_meanw = np.inf
    val_best_acc_meanw = -1
    no_improve_epochs = 0
    train_loss = np.inf
    df_merged = None

    train_metric = utils.MetricCustom(window_size=MA_WINDOW)
    val_metric = utils.MetricCustom(window_size=MA_WINDOW)
    val_loss_metric = utils.MetricCustom(window_size=MA_WINDOW)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    grad_scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    args = utils.get_random_name(args)
    model_save_folder_path = utils.create_directories(args, PATH_RESULTS=PATH_RESULTS)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(os.path.join(PATH_RESULTS, "logs", args.experiment_name + ".log"))],
    )

    slr_model, args = build_model_from_args(args)
    slr_optimizer = builders.get_optimizer(slr_model, args)
    slr_scheduler = builders.get_scheduler(slr_optimizer, args)

    # In-language pretraining: copy every weight except the classification head from another run.
    if getattr(args, "init_from", ""):
        src = torch.load(args.init_from, map_location="cpu", weights_only=False)
        src = src.get("model_state_dict", src)
        src = {k: v for k, v in src.items() if not k.startswith("linear_class")}
        missing, unexpected = slr_model.load_state_dict(src, strict=False)
        print(f"init_from {args.init_from}: loaded {len(src)} tensors; new head: {missing}; unexpected: {unexpected}")
        slr_model.to(device)

    epoch_start = 1
    if args.resume and os.path.exists(os.path.join(model_save_folder_path, LAST_CHECKPOINT)):
        slr_model, slr_optimizer, slr_scheduler, checkpoint = utils.resume_models(
            slr_model, slr_optimizer, slr_scheduler, model_save_folder_path, device
        )
        slr_model.to(device)
        epoch_start = checkpoint["epoch"] + 1
        top_val_acc = checkpoint.get("top_val_acc", 0)
        top_val_acc_meanw = checkpoint.get("top_val_acc_meanw", 0)
        top_val_loss_meanw = checkpoint.get("top_val_loss_meanw", np.inf)
        val_best_acc_meanw = checkpoint.get("val_best_acc_meanw", -1)
        no_improve_epochs = checkpoint.get("no_improve_epochs", no_improve_epochs)
        train_metric = checkpoint.get("train_metric", train_metric)
        val_metric = checkpoint.get("val_metric", val_metric)
        val_loss_metric = checkpoint.get("val_loss_metric", val_loss_metric)

    utils.get_trainable_params(slr_model)

    factory = DataFactory(args, device=device, generator=g)
    train_set, train_loader, val_set, val_loader, test_set, test_loader, class_weights = factory.load_all()
    criterion = builders.get_loss(device, class_weights, args)

    data_utils.save_json(train_set.inv_dict_labels_dataset,
                         os.path.join(model_save_folder_path, "inv_dict_labels_dataset.json"))
    data_utils.save_json(train_set.dict_labels_dataset,
                         os.path.join(model_save_folder_path, "dict_labels_dataset.json"))

    print(f"Starting {args.experiment_name} ({args.model_name}), epochs {epoch_start}..{args.epochs}")
    logging.info("Starting " + args.experiment_name)

    slr_model.train(True)
    slr_model.to(device)
    epoch = epoch_start
    current_lr = slr_optimizer.param_groups[0]["lr"]
    current_weight_decay = slr_optimizer.param_groups[0]["weight_decay"]
    log_values = {}
    val_acc, val_loss = 0, None

    for epoch in range(epoch_start, args.epochs + 1):
        is_best_loss_meanw = False
        start_time = time.time()
        current_lr = slr_optimizer.param_groups[0]["lr"]
        current_weight_decay = slr_optimizer.param_groups[0]["weight_decay"]

        slr_model.train(True)
        train_acc, train_loss, train_acc_top5, train_stats, _, _ = train_epoch(
            slr_model,
            train_loader,
            criterion,
            slr_optimizer,
            device,
            clip_grad_max_norm=args.clip_grad_max_norm,
            epoch=epoch,
            args=args,
            grad_scaler=grad_scaler,
        )
        slr_model.train(False)
        train_acc_meanw = train_metric.update(train_acc)

        if val_loader:
            val_acc, val_loss, val_acc_top5, val_stats, _, _ = evaluate(
                [slr_model], val_loader, criterion, device, prefix="val", epoch=epoch, args=args
            )
            val_acc_meanw = val_metric.update(val_acc)
            val_loss_meanw = val_loss_metric.update(val_loss)

            if val_acc_meanw > val_best_acc_meanw:
                val_best_acc_meanw = val_acc_meanw
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
            if no_improve_epochs >= args.early_stopping_patience:
                print(f"Early stopping! No improvement for {args.early_stopping_patience} consecutive epochs.")
                break

        df_train_stats = get_df_stats(train_set, train_stats, args.num_classes)
        df_val_stats = get_df_stats(val_set, val_stats, args.num_classes)
        log_paper_train = compute_accuracies_paper(df_train_stats, "train_")
        log_paper_val = compute_accuracies_paper(df_val_stats, "val_")
        df_merged = pd.merge(
            df_train_stats.add_prefix("train_"),
            df_val_stats.add_prefix("val_"),
            how="inner",
            left_on="train_gloss",
            right_on="val_gloss",
        )
        df_merged.drop("val_gloss", axis=1, inplace=True)
        df_merged.rename(columns={"train_gloss": "gloss"}, inplace=True)
        total_time = time.time() - start_time

        if val_loader:
            top_val_acc = max(top_val_acc, val_acc)
            top_val_acc_meanw = max(top_val_acc_meanw, val_acc_meanw)
            if val_loss_meanw < top_val_loss_meanw:
                top_val_loss_meanw = val_loss_meanw
                is_best_loss_meanw = True
            log_values = {
                "current_lr": current_lr,
                "current_weight_decay": slr_optimizer.param_groups[0]["weight_decay"],
                "train_acc": train_acc,
                "train_loss": train_loss,
                "train_acc_top5": train_acc_top5,
                "train_acc_meanw": train_acc_meanw,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "val_acc_top5": val_acc_top5,
                "val_best_acc": top_val_acc,
                "val_acc_meanw": val_acc_meanw,
                "val_loss_meanw": val_loss_meanw,
                "top_val_loss_meanw": top_val_loss_meanw,
                "val_best_acc_meanw": val_best_acc_meanw,
                "epoch": epoch,
                "total_time": total_time,
            }
            logging.info(
                f"epoch {epoch} train_loss {train_loss:.5f} val_loss {val_loss:.5f} val_acc {val_acc:.4f} "
                f"val_acc_ma80 {val_acc_meanw:.4f} val_loss_ma80 {val_loss_meanw:.5f}"
            )

        if args.scheduler in ["steplr", "cosine"]:
            slr_scheduler.step()
        if args.scheduler in ["plateu"] and val_acc > 0 and val_loss is not None:
            slr_scheduler.step(val_acc)

        log_values.update(log_paper_train)
        log_values.update(log_paper_val)

        if args.save_checkpoints:
            state = (slr_model, slr_optimizer, slr_scheduler, epoch, train_loss, current_lr, current_weight_decay,
                     top_val_acc, args, top_val_acc_meanw, top_val_loss_meanw, no_improve_epochs, train_metric,
                     val_metric, val_loss_metric)
            utils.save_model(*state, checkpoint_path=os.path.join(model_save_folder_path, LAST_CHECKPOINT))
            if is_best_loss_meanw:
                print("Saving best_loss_meanw model:", model_save_folder_path)
                utils.save_model(*state, checkpoint_path=os.path.join(model_save_folder_path, BEST_CHECKPOINT))
                df_merged.to_csv(os.path.join(model_save_folder_path, "df_merged_best_loss_meanw.csv"), index=False)

    print("Saving last model", os.path.join(model_save_folder_path, LAST_CHECKPOINT))
    utils.save_model(
        slr_model, slr_optimizer, slr_scheduler, epoch, train_loss, current_lr, current_weight_decay, top_val_acc,
        args, top_val_acc_meanw, top_val_loss_meanw, no_improve_epochs, train_metric, val_metric, val_loss_metric,
        checkpoint_path=os.path.join(model_save_folder_path, LAST_CHECKPOINT),
    )

    best_path = os.path.join(model_save_folder_path, BEST_CHECKPOINT)
    if test_loader is not None and not os.path.isfile(best_path):
        print(f"No {BEST_CHECKPOINT} in {model_save_folder_path} (--save_checkpoints=0, or the validation loss was "
              "never finite): skipping the test evaluation")
    elif test_loader is not None:
        log_values = run_test_evaluation(
            BEST_CHECKPOINT, "test_loss", model_save_folder_path, device, args, test_loader, test_set, df_merged,
            criterion, epoch, log_values,
        )

    data_utils.save_json(
        {k: v for k, v in log_values.items() if isinstance(v, (int, float, str, list))},
        os.path.join(model_save_folder_path, "final_metrics.json"),
    )
    data_utils.save_json(
        {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
        os.path.join(model_save_folder_path, "config.json"),
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_save_folder_path
