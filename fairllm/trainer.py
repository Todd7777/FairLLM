from __future__ import annotations

import math
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from .adversary import AdvConfig, DemographicAdversary
from .counterfactual import GroupPrototypes, make_counterfactual, counterfactual_kl
from .data import build_dataloaders, load_csv_dataset, TextCSVConfig
from .losses import CompositeLoss, CompositeLossCfg, equalized_odds_penalty, group_centroid_divergence
from .lora import apply_group_lora, group_context
from .metrics import compute_group_metrics
from .models import FairSequenceModel, ModelCfg


@dataclass
class TrainCfg:
    dataset_csv: str
    text_col: str = "text"
    label_col: str = "label"
    group_col: str = "group"
    model_name: str = "bert-base-uncased"
    lora_rank: int = 8
    lora_modules: Tuple[str, ...] = ("query", "key", "value", "dense")
    batch_size: int = 16
    max_length: int = 256
    num_workers: int = 2
    lr: float = 3e-5
    weight_decay: float = 0.01
    max_epochs: int = 5
    warmup_ratio: float = 0.1
    adv_hidden: int = 256
    adv_dropout: float = 0.1
    adv_lambda_start: float = 0.0
    adv_lambda_end: float = 1.0
    adv_warmup_epochs: int = 1
    cf_tau: float = 0.5
    use_soft_auc: bool = True
    seed: int = 42
    output_dir: str = "runs/fairllm"

    # fairness weights
    lambda_dro: float = 0.5
    lambda_gap: float = 0.5
    lambda_adv: float = 0.1
    lambda_cf: float = 0.1
    lambda_contrast: float = 0.0
    lambda_eo: float = 0.0


def seed_everything(seed: int = 42):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FairTrainer:
    def __init__(self, cfg: TrainCfg):
        self.cfg = cfg
        seed_everything(cfg.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Data
        ds_cfg = TextCSVConfig(
            path=cfg.dataset_csv,
            text_col=cfg.text_col,
            label_col=cfg.label_col,
            group_col=cfg.group_col,
            model_name=cfg.model_name,
            max_length=cfg.max_length,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
        )
        train, val, test, tokenizer, num_labels, num_groups = load_csv_dataset(ds_cfg)
        self.tokenizer = tokenizer
        self.num_labels = num_labels
        self.num_groups = num_groups
        self.dl_train, self.dl_val, self.dl_test = build_dataloaders(
            train, val, test, tokenizer, cfg.batch_size, cfg.num_workers
        )

        # Model
        self.model = FairSequenceModel(ModelCfg(cfg.model_name, num_labels=num_labels)).to(device)
        # Apply group-aware LoRA to backbone
        apply_group_lora(
            self.model, modules=cfg.lora_modules, rank=cfg.lora_rank, num_groups=num_groups
        )

        # Adversary
        self.adversary = DemographicAdversary(
            AdvConfig(in_dim=self.model.classifier.in_features, num_groups=num_groups, hidden=cfg.adv_hidden, dropout=cfg.adv_dropout)
        ).to(device)

        # Prototypes for counterfactuals
        self.prototypes = GroupPrototypes(dim=self.model.classifier.in_features, num_groups=num_groups)
        self.prototypes.to(device)

        # Loss
        self.loss_fn = CompositeLoss(
            CompositeLossCfg(
                num_groups=num_groups,
                lambda_dro=cfg.lambda_dro,
                lambda_gap=cfg.lambda_gap,
                lambda_adv=cfg.lambda_adv,
                lambda_cf=cfg.lambda_cf,
                lambda_contrast=cfg.lambda_contrast,
                use_soft_auc=cfg.use_soft_auc,
            )
        )

        # Optimizer
        params = [p for p in self.model.parameters() if p.requires_grad] + [p for p in self.adversary.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

        # Scheduler
        total_steps = cfg.max_epochs * math.ceil(len(self.dl_train.dataset) / cfg.batch_size)
        warmup = int(cfg.warmup_ratio * total_steps)

        def lr_lambda(step):
            if step < warmup:
                return float(step) / float(max(1, warmup))
            return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup)))

        self.scheduler = LambdaLR(self.optimizer, lr_lambda)

        # Output
        os.makedirs(cfg.output_dir, exist_ok=True)

    def _epoch_adv_lambda(self, epoch: int) -> float:
        if epoch < self.cfg.adv_warmup_epochs:
            return self.cfg.adv_lambda_start
        t = (epoch - self.cfg.adv_warmup_epochs) / max(1, self.cfg.max_epochs - self.cfg.adv_warmup_epochs)
        return (1 - t) * self.cfg.adv_lambda_start + t * self.cfg.adv_lambda_end

    def _step(self, batch: Dict[str, torch.Tensor], epoch: int) -> Tuple[torch.Tensor, Dict[str, float]]:
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        groups = batch["groups"].to(self.device)

        with group_context(groups):
            logits, feats = self.model(input_ids=input_ids, attention_mask=attention_mask)

        adv_lambda = self._epoch_adv_lambda(epoch)
        adv_logits = self.adversary(feats, adv_lambda)

        # Update prototypes then build counterfactuals
        self.prototypes.update(feats.detach(), groups)
        feats_cf = make_counterfactual(feats, groups, self.prototypes, tau=self.cfg.cf_tau)
        logits_cf = self.model.classifier(feats_cf)
        cf_kl = counterfactual_kl(logits, logits_cf)

        # Optional contrastive fairness via centroid alignment
        contrast = None
        if self.cfg.lambda_contrast > 0:
            contrast = group_centroid_divergence(feats, groups, self.num_groups)

        loss, logs = self.loss_fn(logits, labels, groups, adv_logits=adv_logits, cf_kl=cf_kl, contrastive=contrast)

        # Optional equalized odds penalty
        if self.cfg.lambda_eo > 0:
            eo = equalized_odds_penalty(logits, labels, groups, self.num_groups)
            loss = loss + self.cfg.lambda_eo * eo
            logs["eo"] = float(eo.detach().cpu().item())
        logs["adv_lambda"] = float(adv_lambda)
        return loss, logs

    @torch.no_grad()
    def _evaluate(self, dl) -> Dict[str, float]:
        self.model.eval()
        all_logits = []
        all_labels = []
        all_groups = []
        for batch in dl:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            groups = batch["groups"].to(self.device)
            with group_context(groups):
                logits, feats = self.model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            all_groups.append(groups.cpu())
        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)
        groups = torch.cat(all_groups, dim=0)
        metrics = compute_group_metrics(logits, labels, groups, self.num_groups)
        self.model.train()
        return metrics

    def fit(self):
        best_worst_acc = -1.0
        best_state = None
        pbar = tqdm(range(self.cfg.max_epochs), desc="Epochs")
        for epoch in pbar:
            self.model.train()
            epoch_logs: Dict[str, float] = {}
            for batch in tqdm(self.dl_train, desc=f"Train {epoch}", leave=False):
                self.optimizer.zero_grad()
                loss, logs = self._step(batch, epoch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.scheduler.step()
                # aggregate
                for k, v in logs.items():
                    epoch_logs[k] = epoch_logs.get(k, 0.0) + float(v)
            for k in list(epoch_logs.keys()):
                epoch_logs[k] /= max(1, len(self.dl_train))

            val_metrics = self._evaluate(self.dl_val)
            pbar.set_postfix({"worst_acc": f"{val_metrics['worst_acc']:.3f}", "gap": f"{val_metrics['equity_gap_acc']:.3f}"})

            if val_metrics["worst_acc"] > best_worst_acc:
                best_worst_acc = val_metrics["worst_acc"]
                best_state = {
                    "model": self.model.state_dict(),
                    "adversary": self.adversary.state_dict(),
                    "prototypes": self.prototypes.mu,
                    "cfg": asdict(self.cfg),
                }
                torch.save(best_state, os.path.join(self.cfg.output_dir, "best.pt"))

        # Load best and test
        if best_state is not None:
            self.model.load_state_dict(best_state["model"]) 
            self.adversary.load_state_dict(best_state["adversary"]) 
        test_metrics = self._evaluate(self.dl_test)
        torch.save({"val_best_worst_acc": best_worst_acc, "test_metrics": test_metrics}, os.path.join(self.cfg.output_dir, "metrics.pt"))
        return test_metrics
