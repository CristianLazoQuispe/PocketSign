"""Loss, optimiser and scheduler factories (the paper's `Src/signert/loaders/load_{loss,optimizer,scheduler}.py`)."""

import torch
import torch.nn as nn
import torch.optim as optim


def get_loss(device, class_weight, args):
    """Cross-entropy with label smoothing, class-weighted unless `--loss_weighted_factor=0`."""
    if args.loss_weighted_factor != 0:
        class_weight = torch.FloatTensor(class_weight).to(device)
        print("USING CLASS WEIGHT!")
        return nn.CrossEntropyLoss(label_smoothing=args.label_smoothing, weight=class_weight, reduction="mean")
    return nn.CrossEntropyLoss(label_smoothing=args.label_smoothing, reduction="mean")


def get_optimizer(model, args):
    if args.optimizer == "adam":
        return optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    if args.optimizer == "sgd":
        return optim.SGD(model.parameters(), lr=args.lr)
    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def get_scheduler(optimizer, args):
    if args.scheduler == "steplr":
        return optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9995)
    if args.scheduler == "plateu":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            threshold=0.0001,
            threshold_mode="rel",
            cooldown=0,
            min_lr=1e-5,
            eps=1e-8,
        )
    if args.scheduler == "cosine":
        # The paper's schedule: cosine from --lr down to 1e-6 over the --epochs budget.
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    if args.scheduler is None:
        return None
    raise ValueError(f"Unsupported scheduler: {args.scheduler}")
