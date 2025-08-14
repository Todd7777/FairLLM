from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import datasets as hfd
from datasets import ClassLabel
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerBase


@dataclass
class TextCSVConfig:
    path: str
    text_col: str = "text"
    label_col: str = "label"
    group_col: str = "group"
    model_name: str = "bert-base-uncased"
    max_length: int = 256
    batch_size: int = 16
    num_workers: int = 2


def load_csv_dataset(cfg: TextCSVConfig) -> Tuple[hfd.Dataset, hfd.Dataset, hfd.Dataset, PreTrainedTokenizerBase, int, int]:
    """Load CSV with columns [text_col, label_col, group_col]. Split 80/10/10.

    Returns train, val, test datasets mapped with tokenization and tensor columns, tokenizer, num_labels, num_groups.
    """
    path = Path(cfg.path)
    ds = hfd.load_dataset("csv", data_files=str(path))['train']
    # normalize types to ClassLabel when possible
    if not isinstance(ds.features[cfg.label_col], ClassLabel):
        ds = ds.class_encode_column(cfg.label_col)
    if not isinstance(ds.features[cfg.group_col], ClassLabel):
        ds = ds.class_encode_column(cfg.group_col)

    # extract cardinalities
    if isinstance(ds.features[cfg.label_col], ClassLabel):
        num_labels = int(ds.features[cfg.label_col].num_classes)
    else:
        num_labels = len(set(ds[cfg.label_col]))
    if isinstance(ds.features[cfg.group_col], ClassLabel):
        num_groups = int(ds.features[cfg.group_col].num_classes)
    else:
        num_groups = len(set(ds[cfg.group_col]))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)

    def tokenize(batch):
        toks = tokenizer(batch[cfg.text_col], truncation=True, max_length=cfg.max_length, padding=False)
        toks['labels'] = batch[cfg.label_col]
        toks['groups'] = batch[cfg.group_col]
        return toks

    ds = ds.train_test_split(test_size=0.2, seed=42)
    val_test = ds['test'].train_test_split(test_size=0.5, seed=42)
    train, val, test = ds['train'], val_test['train'], val_test['test']

    train = train.map(tokenize, batched=True, remove_columns=train.column_names)
    val = val.map(tokenize, batched=True, remove_columns=val.column_names)
    test = test.map(tokenize, batched=True, remove_columns=test.column_names)

    cols = ['input_ids', 'attention_mask', 'token_type_ids', 'labels', 'groups']
    train.set_format(type='torch', columns=[c for c in cols if c in train.column_names])
    val.set_format(type='torch', columns=[c for c in cols if c in val.column_names])
    test.set_format(type='torch', columns=[c for c in cols if c in test.column_names])

    return train, val, test, tokenizer, num_labels, num_groups


class DataCollator:
    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict]):
        labels = torch.tensor([int(f['labels']) for f in features], dtype=torch.long)
        groups = torch.tensor([int(f['groups']) for f in features], dtype=torch.long)
        keep_keys = [k for k in features[0].keys() if k in ('input_ids', 'attention_mask', 'token_type_ids')]
        pad_inputs = [{k: f[k] for k in keep_keys if k in f} for f in features]
        batch = self.tokenizer.pad(pad_inputs, return_tensors='pt')
        batch['labels'] = labels
        batch['groups'] = groups
        return batch


def build_dataloaders(train: hfd.Dataset, val: hfd.Dataset, test: hfd.Dataset, tokenizer: PreTrainedTokenizerBase, batch_size: int, num_workers: int = 2):
    collate = DataCollator(tokenizer)
    dl_train = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate)
    dl_val = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate)
    dl_test = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate)
    return dl_train, dl_val, dl_test


def write_synthetic_csv(path: str, n: int = 2000, p_spur: float = 0.8, seed: int = 42):
    """Generate a synthetic dataset with spurious correlation across two groups.

    - 2 groups (g=0,1)
    - Binary labels y in {0,1}
    - Text contains a spurious token tied to group and label with probability p_spur.
    """
    import random
    random.seed(seed)

    def gen_example():
        g = random.randint(0, 1)
        y = random.randint(0, 1)
        base = ["patient", "report", "findings", "normal", "abnormal", "mild", "severe"]
        text = " ".join(random.sample(base, k=min(len(base), 5)))
        if random.random() < p_spur:
            token = "token_A" if (g == 0 and y == 1) or (g == 1 and y == 0) else "token_B"
            text = token + " " + text
        return {"text": text, "label": y, "group": g}

    rows = [gen_example() for _ in range(n)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label", "group"]) 
        w.writeheader()
        w.writerows(rows)
    return str(path)
