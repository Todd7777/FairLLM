from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x


def compute_group_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    group_ids: torch.Tensor,
    num_groups: int,
) -> Dict[str, float]:
    """Compute overall and per-group metrics.

    Metrics: accuracy, macro-F1, worst-group accuracy, AUC (binary when applicable),
    equity gap on accuracy.
    """
    if logits.ndim == 2:
        preds = logits.argmax(dim=-1)
        if logits.size(-1) == 2:
            scores_pos = torch.softmax(logits, dim=-1)[:, 1]
        else:
            scores_pos = None
    else:
        preds = (logits > 0).long()
        scores_pos = torch.sigmoid(logits)

    y_true = _to_numpy(labels)
    y_pred = _to_numpy(preds)
    overall_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

    accs = []
    aucs = []
    for g in range(num_groups):
        mask = (group_ids == g)
        if mask.any():
            yt = _to_numpy(labels[mask])
            yp = _to_numpy(preds[mask])
            accs.append(float(accuracy_score(yt, yp)))
            if scores_pos is not None:
                ysp = _to_numpy(scores_pos[mask])
                # try AUC if both classes exist; else skip
                if len(np.unique(yt)) == 2:
                    try:
                        aucs.append(float(roc_auc_score(yt, ysp)))
                    except Exception:
                        pass
        else:
            accs.append(float("nan"))

    worst_group_acc = float(np.nanmin(np.array(accs)))
    equity_gap_acc = float(np.nanmax(np.array(accs)) - np.nanmin(np.array(accs)))
    mean_auc = float(np.mean(aucs)) if aucs else 0.0

    metrics = {
        "acc": overall_acc,
        "macro_f1": macro_f1,
        "worst_acc": worst_group_acc,
        "equity_gap_acc": equity_gap_acc,
        "mean_auc": mean_auc,
    }
    return metrics
