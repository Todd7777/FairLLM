from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


@dataclass
class ModelCfg:
    model_name: str
    num_labels: int
    dropout: float = 0.1


class FairSequenceModel(nn.Module):
    """Backbone transformer + simple classifier head.

    Exposes pooled features for auxiliary losses and adversary.
    """

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.config = AutoConfig.from_pretrained(cfg.model_name)
        self.backbone = AutoModel.from_pretrained(cfg.model_name, add_pooling_layer=False)
        hidden = getattr(self.config, "hidden_size", None) or getattr(self.config, "d_model", None)
        if hidden is None:
            raise ValueError("Cannot infer hidden size from model config")
        self.feature_dropout = nn.Dropout(cfg.dropout)
        self.classifier = nn.Linear(hidden, cfg.num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state  # [B, T, H]
        # CLS pooling if token exists else mean-pool
        if x.size(1) > 1:
            feats = x[:, 0]
        else:
            feats = x.mean(dim=1)
        feats = self.feature_dropout(feats)
        logits = self.classifier(feats)
        return logits, feats
