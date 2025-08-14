from __future__ import annotations

import contextlib
import contextvars
import math
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Thread-local storage for group-ids to enable seamless model.forward calls
_GROUP_IDS_CTX: contextvars.ContextVar[Optional[torch.Tensor]] = contextvars.ContextVar(
    "fairllm_group_ids", default=None
)


@contextlib.contextmanager
def group_context(group_ids: Optional[torch.Tensor]):
    """Context manager to make group ids available to GroupLoRALinear.

    Args:
        group_ids: Long tensor of shape [batch], values in [0, G-1]
    """
    token = _GROUP_IDS_CTX.set(group_ids)
    try:
        yield
    finally:
        _GROUP_IDS_CTX.reset(token)


class GroupLoRALinear(nn.Module):
    """Group-aware LoRA adapter.

    Formula: y = x W + scale * ((x A) ⊙ s_g) B
      - A: [in, r] shared across groups
      - B: [r, out] shared across groups
      - s_g: [r] diagonal per group g (learned)

    This layer wraps a linear transformation but only learns the low-rank adapters
    and per-group scales, leaving the base linear frozen if provided.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_groups: int,
        alpha: float = 16.0,
        dropout: float = 0.0,
        bias: bool = True,
        base_linear: Optional[nn.Linear] = None,
        init_scale: float = 1e-4,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.num_groups = num_groups
        self.scaling = alpha / rank

        if base_linear is None:
            self.base = nn.Linear(in_features, out_features, bias=bias)
        else:
            self.base = base_linear
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(in_features, rank))
        self.lora_B = nn.Parameter(torch.empty(rank, out_features))
        # Per-group diagonal scales [G, r]
        self.scales = nn.Parameter(torch.ones(num_groups, rank) * init_scale)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        # scales already initialized

    def forward(self, x: torch.Tensor, group_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Base path
        y = self.base(x)

        # Determine group ids from context if not provided
        if group_ids is None:
            group_ids = _GROUP_IDS_CTX.get()
        if group_ids is None:
            # No fairness conditioning; behave like standard LoRA shared across groups
            s = self.scales.mean(dim=0, keepdim=True)  # [1, r]
        else:
            if group_ids.dim() == 0:
                group_ids = group_ids.unsqueeze(0)
            # Expect batch-first shapes for x: [B, ..., in]
            # Compute per-sample scale selection
            s = self.scales[group_ids]  # [B, r]

        # Compute LoRA path
        # Support x of shape [B, *, in]
        x_shape = x.shape
        if group_ids is None:
            # fallback: treat as single-batch
            x_flat = x.view(-1, x_shape[-1])
            z = x_flat @ self.lora_A  # [N, r]
            z = self.dropout(z)
            out = z @ self.lora_B  # [N, out]
            return y + self.scaling * out.view(*x_shape[:-1], self.out_features)
        else:
            # We assume first dimension is batch
            if x.dim() == 2:
                # [B, in]
                z = (x @ self.lora_A) * s  # broadcast [B, r]
                z = self.dropout(z)
                out = z @ self.lora_B  # [B, out]
                return y + self.scaling * out
            else:
                # [B, T, in] or [B, *, in]
                B = x.shape[0]
                x_flat = x.view(B, -1, self.in_features)
                z = x_flat @ self.lora_A  # [B, N, r]
                z = z * s.unsqueeze(1)  # [B, N, r]
                z = self.dropout(z)
                out = z @ self.lora_B  # [B, N, out]
                out = out.view(*x_shape[:-1], self.out_features)
                return y + self.scaling * out


def apply_group_lora(
    model: nn.Module,
    modules: Iterable[str],
    rank: int,
    num_groups: int,
    alpha: float = 16.0,
    dropout: float = 0.0,
    init_scale: float = 1e-4,
    freeze_base: bool = True,
) -> nn.Module:
    """Wrap specified Linear submodules with GroupLoRALinear.

    Args:
        model: nn.Module to be modified in-place.
        modules: iterable of module name substrings to match, e.g., ["q_proj", "v_proj", "out_proj", "fc1", "fc2"].
        rank: LoRA rank r.
        num_groups: number of demographic groups.
    Returns:
        The modified model.
    """
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(m in name for m in modules):
            parent_name = name.rsplit(".", 1)[0]
            attr_name = name.split(".")[-1]
            parent = model
            if parent_name:
                for p in parent_name.split("."):
                    parent = getattr(parent, p)
            wrapped = GroupLoRALinear(
                module.in_features,
                module.out_features,
                rank=rank,
                num_groups=num_groups,
                alpha=alpha,
                dropout=dropout,
                bias=module.bias is not None,
                base_linear=module,
                init_scale=init_scale,
                freeze_base=freeze_base,
            )
            setattr(parent, attr_name, wrapped)
    return model
