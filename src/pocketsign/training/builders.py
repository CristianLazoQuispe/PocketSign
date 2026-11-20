"""Loss, optimiser and learning-rate schedule."""

import torch
import torch.nn as nn
import torch.optim as optim


def get_loss(device, class_weight, args):
    """Cross-entropy with label smoothing, class-weighted unless `--loss_weighted_factor=0`."""
    if args.loss_weighted_factor != 0:
        class_weight = torch.FloatTensor(class_weight).to(device)
        return nn.CrossEntropyLoss(label_smoothing=args.label_smoothing, weight=class_weight, reduction="mean")
    return nn.CrossEntropyLoss(label_smoothing=args.label_smoothing, reduction="mean")


def get_optimizer(model, args):
    if args.optimizer != "adamw":
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))


def get_scheduler(optimizer, args):
    """Cosine annealing from `--lr` down to 1e-6 over `--epochs`, stepped once per epoch."""
    return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
