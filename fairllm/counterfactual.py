from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupPrototypes:
    """Track running mean prototypes per group in feature space.

    Uses exponential moving average (EMA).
    """

    def __init__(self, dim: int, num_groups: int, momentum: float = 0.9, device: Optional[torch.device] = None):
        self.num_groups = num_groups
        self.dim = dim
        self.momentum = momentum
        self.device = device
        self.mu = torch.zeros(num_groups, dim, device=device)
        self.count = torch.zeros(num_groups, device=device)
        self._initialized = False

    def to(self, device: torch.device):
        self.device = device
        self.mu = self.mu.to(device)
        self.count = self.count.to(device)
        return self

    @torch.no_grad()
    def update(self, feats: torch.Tensor, group_ids: torch.Tensor):
        if feats.ndim > 2:
            feats = feats.mean(dim=1)
        for g in range(self.num_groups):
            mask = (group_ids == g)
            if mask.any():
                m = feats[mask].mean(dim=0)
                if not self._initialized and self.count[g] == 0:
                    self.mu[g] = m
                else:
                    self.mu[g] = self.momentum * self.mu[g] + (1 - self.momentum) * m
                self.count[g] += mask.sum()
        self._initialized = True

    def prototype(self, g: int) -> torch.Tensor:
        return self.mu[g]


def make_counterfactual(
    feats: torch.Tensor,
    src_group: torch.Tensor,
    prototypes: GroupPrototypes,
    tau: float = 0.5,
    target_group: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Create counterfactual features by moving features toward another group's prototype.

    x_cf = x + tau * (mu_t - mu_s)
    """
    if feats.ndim > 2:
        x = feats.mean(dim=1)
    else:
        x = feats
    B, D = x.shape
    device = x.device
    if target_group is None:
        # pick a different group uniformly at random
        rand = torch.randint(low=0, high=prototypes.num_groups, size=(B,), device=device)
        target_group = (rand + (rand == src_group).long()) % prototypes.num_groups
    mu_s = prototypes.mu[src_group]
    mu_t = prototypes.mu[target_group]
    x_cf = x + tau * (mu_t - mu_s)
    return x_cf


def counterfactual_kl(logits: torch.Tensor, logits_cf: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    p = F.log_softmax(logits / temperature, dim=-1)
    q = F.softmax(logits_cf / temperature, dim=-1)
    kl = F.kl_div(p, q, reduction="batchmean")
    return kl
