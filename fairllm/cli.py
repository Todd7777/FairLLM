from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from .trainer import FairTrainer, TrainCfg
from .data import write_synthetic_csv


def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(prog="fairllm", description="FairLLM: Equity-Integrated LoRA for LLMs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_train = sub.add_parser("train", help="Train FairLLM on a CSV dataset")
    ap_train.add_argument("--config", type=str, required=False, help="YAML config path")
    ap_train.add_argument("--dataset_csv", type=str, help="Path to CSV with text,label,group columns")
    ap_train.add_argument("--output_dir", type=str, default="runs/fairllm")
    ap_train.add_argument("--model_name", type=str, default="bert-base-uncased")
    ap_train.add_argument("--max_epochs", type=int, default=5)
    ap_train.add_argument("--batch_size", type=int, default=16)
    ap_train.add_argument("--lora_rank", type=int, default=8)

    ap_synth = sub.add_parser("make_synth", help="Generate a synthetic CSV dataset")
    ap_synth.add_argument("--out", type=str, required=True)
    ap_synth.add_argument("--n", type=int, default=2000)
    ap_synth.add_argument("--p_spur", type=float, default=0.8)

    args = ap.parse_args()

    if args.cmd == "make_synth":
        path = write_synthetic_csv(args.out, n=args.n, p_spur=args.p_spur)
        print(f"Wrote {path}")
        return

    if args.cmd == "train":
        cfg_dict = {}
        if args.config:
            cfg_dict.update(load_cfg(args.config))
        # CLI overrides
        override = {k: v for k, v in vars(args).items() if k not in ("cmd", "config") and v is not None}
        cfg_dict.update(override)
        # Required
        if "dataset_csv" not in cfg_dict:
            ap.error("--dataset_csv is required unless provided in --config")
        cfg = TrainCfg(**cfg_dict)
        trainer = FairTrainer(cfg)
        metrics = trainer.fit()
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
