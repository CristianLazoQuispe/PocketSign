"""One training epoch (the paper's `Src/signert/training/train_util.py`), behaviour unchanged.

AMP autocast + GradScaler, gradient clipping at `--clip_grad_max_norm` (0.5), and mixup on one-hot labels
with lambda ~ Beta(alpha, alpha), applied to a batch with probability 0.3 from epoch 10 on.
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils as nn_utils
import tqdm
from sklearn.metrics import f1_score

N_STATS = 2800  # upper bound on the number of classes the per-class counters cover


def mixup_inputs(inputs, labels, num_classes, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = inputs.size(0)
    index = torch.randperm(batch_size).to(inputs.device)
    mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
    labels_onehot = F.one_hot(labels, num_classes).float()
    mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[index]
    return mixed_inputs, mixed_labels


def process_instance(model, criterion, inputs, masks, labels, use_mixup=False, alpha=0.4, num_classes=None):
    """Forward one batch and return the outputs and the loss."""
    with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
        if use_mixup:
            inputs, mixed_labels = mixup_inputs(inputs, labels, num_classes, alpha)
            outputs = model(inputs, masks)
            loss = criterion(outputs, mixed_labels)  # soft labels
        else:
            outputs = model(inputs, masks)
            loss = criterion(outputs, labels)
    return outputs, loss


def update_optimizer(model, optimizer, grad_scaler, clip_grad_max_norm, lr_scheduler):
    """Gradient step with AMP: unscale, clip, step, update the scale, zero the gradients."""
    if grad_scaler:
        grad_scaler.unscale_(optimizer)
    nn_utils.clip_grad_norm_(model.parameters(), clip_grad_max_norm)
    if grad_scaler:
        grad_scaler.step(optimizer)
        grad_scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if lr_scheduler:
        lr_scheduler.step()


def train_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    clip_grad_max_norm=0.5,
    epoch=0,
    args=None,
    grad_scaler=None,
    lr_scheduler=None,
):
    """Run one training epoch; returns (acc, loss, top-5 acc, per-class stats, first-batch clips, names)."""
    running_loss = 0
    pred_correct, pred_top_5, pred_all = 0, 0, 0
    stats = {i: [0, 0, 0] for i in range(N_STATS)}

    labels_original, labels_predicted = [], []
    optimizer.zero_grad(set_to_none=True)
    first_batch_inputs, first_batch_labels = None, None

    with tqdm.tqdm(
        dataloader,
        total=len(dataloader),
        desc=f"Train Epoch {epoch + 1}:",
        bar_format="{desc:<18.23}{percentage:3.0f}%|{bar:20}{r_bar}",
    ) as tepoch:
        for i, data in enumerate(tepoch):
            inputs_total, masks_total, labels_total, videos_name_total, _ = data
            if i == 0:
                first_batch_labels = videos_name_total
                first_batch_inputs = [inputs_total[j][~masks_total[j]] for j in range(len(inputs_total))]
            inputs_total = inputs_total.to(device)
            masks_total = masks_total.to(device)
            labels_total = labels_total.to(device)

            use_mixup = args.use_mixup and (epoch >= 10) and (np.random.rand() < 0.3)
            outputs, loss = process_instance(
                model,
                criterion,
                inputs_total,
                masks_total,
                labels_total,
                use_mixup=use_mixup,
                alpha=args.mixup_alpha,
                num_classes=args.num_classes,
            )
            if grad_scaler:
                grad_scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += loss.item()
            update_optimizer(model, optimizer, grad_scaler, clip_grad_max_norm, lr_scheduler)

            probs = torch.nn.functional.softmax(outputs, dim=1)
            preds_top1 = torch.argmax(probs, dim=1)
            preds_top5 = torch.topk(probs, k=5, dim=1).indices
            # reshape, not squeeze: a last batch of one clip must stay 1-D
            labels_total = labels_total.reshape(-1).to(preds_top1.device)

            for idx in range(len(preds_top1)):
                label_predicted = int(preds_top1[idx])
                label_original = int(labels_total[idx])
                labels_predicted.append(label_predicted)
                labels_original.append(label_original)
                if label_predicted == label_original:
                    stats[label_original][0] += 1
                    pred_correct += 1
                if label_original in preds_top5[idx].tolist():
                    stats[label_original][1] += 1
                    pred_top_5 += 1
                stats[label_original][2] += 1
                pred_all += 1

            tepoch.set_postfix(m_loss=running_loss / pred_all, m_acc=pred_correct / pred_all)

    pred_all = max(1, pred_all)
    train_loss = None if running_loss == 0 else running_loss / pred_all
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train_acc = f1_score(labels_original, labels_predicted, average="micro", zero_division=0)
    return train_acc, train_loss, (pred_top_5 / pred_all), stats, first_batch_inputs, first_batch_labels
