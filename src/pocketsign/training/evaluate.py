"""Evaluation pass and the paper's accuracy metrics (the paper's `Src/signert/training/evaluate_util.py`).

The four numbers: per-instance top-1 / top-5 (the accuracy reported in every table) and per-class
(macro) top-1 / top-5. `evaluate` accepts a list of models and averages their logits.
"""

import pandas as pd
import torch
import tqdm
from sklearn.metrics import f1_score

from .train_loop import N_STATS


def compute_accuracies_paper(df_stats, prefix=""):
    total_samples = df_stats["n_total"].sum()
    return {
        f"{prefix}Per-Inst Top-1": df_stats["n_success"].sum() / total_samples,
        f"{prefix}Per-Inst Top-5": df_stats["n_top5_success"].sum() / total_samples,
        f"{prefix}Per-Class Top-1": df_stats["gloss_acc"].mean(),
        f"{prefix}Per-Class Top-5": df_stats["gloss_top5_acc"].mean(),
    }


def get_df_stats(data_set, stats, num_classes):
    stats = {data_set.inv_dict_labels_dataset[k]: v for k, v in stats.items() if k < num_classes}
    df_stats = pd.DataFrame(stats.items(), columns=["gloss", "n_success_n_total"])
    df_stats[["n_success", "n_top5_success", "n_total"]] = pd.DataFrame(
        df_stats["n_success_n_total"].tolist(), index=df_stats.index
    )
    df_stats.drop(columns=["n_success_n_total"], inplace=True)
    df_stats["gloss_acc"] = df_stats["n_success"] / df_stats["n_total"]
    df_stats["gloss_top5_acc"] = df_stats["n_top5_success"] / df_stats["n_total"]
    return df_stats.sort_values(by="gloss")


def process_instance(list_slrt_model, criterion, inputs, masks, labels, weights=None):
    """Forward one batch through every model, average (or weight) the logits, return outputs and loss."""
    with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
        ensemble_outputs = []
        outputs_total = 0
        for idx, model in enumerate(list_slrt_model):
            model.eval()
            outputs = model(inputs, masks)
            if weights is not None:
                outputs_total += outputs * weights[idx]
            else:
                ensemble_outputs.append(outputs)
        outputs = outputs_total if weights is not None else torch.stack(ensemble_outputs).mean(dim=0)
        loss = criterion(outputs, labels)
    return outputs, loss


def evaluate(list_slrt_model, dataloader, criterion, device, epoch=0, args=None, prefix="val", weights=None,
             return_predictions=False):
    """One evaluation pass; returns (acc, loss, top-5 acc, per-class stats, first-batch clips, names).

    With `return_predictions=True` a seventh element is added: a list of
    `(video_name, label_index, top5_indices, top5_probs)` per clip, in loader order.
    """
    pred_correct, pred_top_5, pred_all = 0, 0, 0
    running_loss = 0.0
    stats = {i: [0, 0, 0] for i in range(N_STATS)}
    labels_original, labels_predicted = [], []
    first_batch_inputs, first_batch_labels = None, None
    predictions = []

    with torch.no_grad(), tqdm.tqdm(
        dataloader,
        total=len(dataloader),
        desc=f"{prefix} Epoch {epoch + 1}:",
        bar_format="{desc:<18.23}{percentage:3.0f}%|{bar:20}{r_bar}",
    ) as tepoch:
        for i, data in enumerate(tepoch):
            inputs_total, masks_total, labels_total, videos_name_total, _ = data
            if i == 0:
                first_batch_labels = videos_name_total
                first_batch_inputs = [inputs_total[j][~masks_total[j]] for j in range(len(inputs_total))]
            inputs_total = inputs_total.to(device)
            masks_total = masks_total.to(device).to(torch.bool)
            labels_total = labels_total.to(device)

            outputs, loss = process_instance(
                list_slrt_model, criterion, inputs_total, masks_total, labels_total, weights=weights
            )
            running_loss += loss.item()

            probs = torch.nn.functional.softmax(outputs, dim=1)
            preds_top1 = torch.argmax(probs, dim=1)
            top5 = torch.topk(probs, k=min(5, probs.shape[1]), dim=1)
            preds_top5 = top5.indices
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
                if return_predictions:
                    predictions.append(
                        (videos_name_total[idx], label_original, preds_top5[idx].tolist(),
                         [float(p) for p in top5.values[idx].tolist()])
                    )

            tepoch.set_postfix(m_loss=running_loss / pred_all, m_acc=pred_correct / pred_all)

    pred_all = max(1, pred_all)
    val_loss = None if running_loss == 0 else running_loss / pred_all
    val_acc = f1_score(labels_original, labels_predicted, average="micro", zero_division=0)
    out = (val_acc, val_loss, (pred_top_5 / pred_all), stats, first_batch_inputs, first_batch_labels)
    if return_predictions:
        out = out + (predictions,)
    return out
