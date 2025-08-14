from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GRLOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grl(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    """Gradient reversal layer: identity in forward, scales negative gradient in backward."""
    return _GRLOp.apply(x, float(lambd))


@dataclass
class AdvConfig:
    in_dim: int
    num_groups: int
    hidden: int = 256
    dropout: float = 0.1


class DemographicAdversary(nn.Module):
    """Adversary to obfuscate demographic information via GRL.

    Usage:
        logits_g = adv(features, lambd)
        loss_adv = F.cross_entropy(logits_g, group_ids)
    """

    def __init__(self, cfg: AdvConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.in_dim, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.num_groups),
        )

    def forward(self, features: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return self.net(grl(features, lambd))
