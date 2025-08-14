from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_mean(values: torch.Tensor, group_ids: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Mean per group over a 1D tensor of values.

    Args:
        values: [B]
        group_ids: [B]
        num_groups: int
    Returns:
        risks: [G]
    """
    device = values.device
    sums = torch.zeros(num_groups, device=device)
    counts = torch.zeros(num_groups, device=device)
    for g in range(num_groups):
        mask = (group_ids == g)
        if mask.any():
            sums[g] = values[mask].mean()
            counts[g] = 1.0
    # if a group not present, keep 0 and mark count 0 -> later handled
    return sums, counts


def cross_entropy_per_sample(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, labels, reduction="none")


def dro_group_risk(group_risks: torch.Tensor, group_present: torch.Tensor, eta: float = 0.0) -> torch.Tensor:
    """Worst-group risk; optional eta for smoothing (like CVaR with small tail).

    Args:
        group_risks: [G]
        group_present: [G] 1 if present in batch, else 0
    """
    # Avoid picking missing groups by setting -inf
    masked = torch.where(group_present > 0, group_risks, torch.tensor(float("-inf"), device=group_risks.device))
    worst = torch.max(masked)
    if eta <= 0:
        return worst
    # Simple smooth approx: log-sum-exp smoothing
    valid = masked[masked > -float("inf")]
    return torch.logsumexp(valid / eta, dim=0) * eta


def equity_gap_penalty(group_risks: torch.Tensor, group_present: torch.Tensor) -> torch.Tensor:
    masked = torch.where(group_present > 0, group_risks, torch.nan)
    max_risk = torch.nanmax(masked)
    min_risk = torch.nanmin(masked)
    gap = max_risk - min_risk
    return torch.nan_to_num(gap, nan=0.0)


def equalized_odds_penalty(logits: torch.Tensor, labels: torch.Tensor, group_ids: torch.Tensor, num_groups: Optional[int] = None) -> torch.Tensor:
    """Simple equalized odds penalty: average absolute difference in TPR and FPR across groups.

    Works for binary classification where logits has shape [B, 2] or [B].
    """
    if logits.ndim == 2 and logits.size(-1) == 2:
        probs = torch.softmax(logits, dim=-1)[:, 1]
    else:
        probs = torch.sigmoid(logits.squeeze(-1))
    y_true = labels.float()
    y_pred = (probs >= 0.5).float()
    if num_groups is None:
        num_groups = int(group_ids.max().item()) + 1
    tprs = []
    fprs = []
    for g in range(num_groups):
        mask = (group_ids == g)
        if not mask.any():
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        pos = (yt == 1)
        neg = (yt == 0)
        tpr = (yp[pos] == 1).float().mean() if pos.any() else torch.tensor(0.0, device=logits.device)
        fpr = (yp[neg] == 1).float().mean() if neg.any() else torch.tensor(0.0, device=logits.device)
        tprs.append(tpr)
        fprs.append(fpr)
    if len(tprs) <= 1:
        return torch.tensor(0.0, device=logits.device)
    tprs = torch.stack(tprs)
    fprs = torch.stack(fprs)
    return (tprs.max() - tprs.min()) + (fprs.max() - fprs.min())


def soft_auc_loss_binary(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Pairwise logistic loss approximating 1 - AUC for binary classification.
    Returns average over all pos-neg pairs. If no pairs, returns 0.
    """
    if logits.ndim == 2 and logits.size(-1) == 2:
        s = logits[:, 1] - logits[:, 0]
    else:
        # Assume single logit already denotes positive score
        s = logits.squeeze(-1)
    y = labels.float()
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.tensor(0.0, device=logits.device)
    # Compute matrix of pairwise differences
    diff = (neg.unsqueeze(0) - pos.unsqueeze(1)) / temperature  # [P, N]
    return torch.log1p(torch.exp(diff)).mean()


@dataclass
class CompositeLossCfg:
    num_groups: int
    lambda_dro: float = 0.5
    lambda_gap: float = 0.5
    lambda_adv: float = 0.1
    lambda_cf: float = 0.1
    lambda_contrast: float = 0.0
    use_soft_auc: bool = False


class CompositeLoss(nn.Module):
    """Composite loss combining task loss and fairness regularizers.

    This uses per-group cross-entropy risks as a surrogate for diagnostic risk and optionally
    adds soft-AUC loss to align with the paper's equity-penalized AUC objective.
    """

    def __init__(self, cfg: CompositeLossCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        group_ids: torch.Tensor,
        adv_logits: Optional[torch.Tensor] = None,
        cf_kl: Optional[torch.Tensor] = None,
        contrastive: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = labels.shape[0]
        num_groups = self.cfg.num_groups

        # Task loss
        task_loss = F.cross_entropy(logits, labels)

        # Group risks
        per_sample = cross_entropy_per_sample(logits, labels)
        risks, present = group_mean(per_sample.detach(), group_ids, num_groups)
        present = (present > 0).float()
        dro = dro_group_risk(risks, present)
        gap = equity_gap_penalty(risks, present)

        # Optional soft AUC surrogate encourages higher AUC per group
        if self.cfg.use_soft_auc:
            # average over groups
            auc_losses = []
            for g in range(num_groups):
                mask = (group_ids == g)
                if mask.any():
                    auc_losses.append(soft_auc_loss_binary(logits[mask], labels[mask]))
            soft_auc = torch.stack(auc_losses).mean() if auc_losses else torch.tensor(0.0, device=logits.device)
        else:
            soft_auc = torch.tensor(0.0, device=logits.device)

        total = task_loss
        total = total + self.cfg.lambda_dro * dro + self.cfg.lambda_gap * gap + soft_auc

        if adv_logits is not None:
            adv_loss = F.cross_entropy(adv_logits, group_ids)
            total = total + self.cfg.lambda_adv * adv_loss
        else:
            adv_loss = torch.tensor(0.0, device=logits.device)

        if cf_kl is not None:
            total = total + self.cfg.lambda_cf * cf_kl
        else:
            cf_kl = torch.tensor(0.0, device=logits.device)

        if contrastive is not None and self.cfg.lambda_contrast > 0:
            total = total + self.cfg.lambda_contrast * contrastive
        else:
            contrastive = torch.tensor(0.0, device=logits.device)

        stats = {
            "task": float(task_loss.detach().cpu().item()),
            "dro": float(dro.detach().cpu().item()),
            "gap": float(gap.detach().cpu().item()),
            "soft_auc": float(soft_auc.detach().cpu().item()),
            "adv": float(adv_loss.detach().cpu().item()),
            "cf_kl": float(cf_kl.detach().cpu().item()),
            "contrast": float(contrastive.detach().cpu().item()),
        }
        return total, stats


def group_centroid_divergence(features: torch.Tensor, group_ids: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Mean pairwise squared distance between group centroids.

    Minimizing this encourages alignment of representations across demographic groups.
    """
    if features.ndim > 2:
        features = features.mean(dim=1)
    centroids = []
    for g in range(num_groups):
        mask = (group_ids == g)
        if mask.any():
            centroids.append(features[mask].mean(dim=0))
    if len(centroids) <= 1:
        return torch.tensor(0.0, device=features.device)
    C = torch.stack(centroids)
    # pairwise squared distances
    dists = ((C.unsqueeze(1) - C.unsqueeze(0)) ** 2).sum(dim=-1)
    # take upper triangular mean excluding diagonal
    triu_indices = torch.triu_indices(dists.size(0), dists.size(1), offset=1)
    vals = dists[triu_indices[0], triu_indices[1]]
    return vals.mean()
