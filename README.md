# FairLLM

A research-grade fairness adaptation framework for LLMs that extends and strengthens FairLoRA with:

- Group-aware LoRA (shared U/V with per-group diagonal scales S_g)
- Equity-penalized learning objective (worst-group AUC gap / DRO)
- Adversarial demographic obfuscation (gradient reversal)
- Counterfactual consistency via group-centroid interpolation
- Multi-modal contrastive fairness hooks (label prototypes + centroid divergence)

## Quickstart

Prereqs: Python 3.9+, recent PyTorch (with CUDA if available).

1) Install

```bash
pip install -U pip
pip install -e .
```

2) Generate a synthetic dataset and train

```bash
make quickstart
```

This will:
- create `data/synth.csv` with spurious correlations
- train BERT with Group-aware LoRA and fairness losses for a few epochs
- write checkpoints/metrics to `runs/fairllm/`

Alternatively, run explicitly:

```bash
python -m fairllm.cli make_synth --out data/synth.csv --n 1000 --p_spur 0.8
fairllm train --config examples/quickstart.yaml
```

## CLI

```bash
fairllm train --dataset_csv <path.csv> [--output_dir runs/fairllm] [--model_name bert-base-uncased] \
  [--max_epochs 5] [--batch_size 16] [--lora_rank 8] [--config examples/quickstart.yaml]

python -m fairllm.cli make_synth --out data/synth.csv --n 2000 --p_spur 0.8
```

YAML config (see `examples/quickstart.yaml`) fields map to `TrainCfg` in `fairllm/trainer.py`:

```yaml
dataset_csv: data/synth.csv
text_col: text
label_col: label
group_col: group
model_name: bert-base-uncased
lora_rank: 8
lora_modules: ["query", "key", "value", "dense"]
max_epochs: 3
batch_size: 16
lr: 3e-5
weight_decay: 0.01
lambda_dro: 0.7
lambda_gap: 0.3
lambda_adv: 0.1
lambda_cf: 0.1
use_soft_auc: true
```

## Design Mapping

- __Group-aware LoRA__: `fairllm/lora.py` → `GroupLoRALinear`, `apply_group_lora()`, `group_context()`
- __Adversarial obfuscation__: `fairllm/adversary.py` → GRL and `DemographicAdversary`
- __Counterfactual consistency__: `fairllm/counterfactual.py` → `GroupPrototypes`, `make_counterfactual()`, `counterfactual_kl()`
- __Multi-loss fairness__: `fairllm/losses.py` → `CompositeLoss`, DRO worst-group, equity gap, soft AUC, equalized odds, centroid divergence
- __Metrics__: `fairllm/metrics.py` → overall, per-group, worst-group
- __Trainer__: `fairllm/trainer.py` → `FairTrainer`, `TrainCfg`
- __CLI__: `fairllm/cli.py`
- __Data utilities__: `fairllm/data.py` → CSV loader, tokenization, collator, `write_synthetic_csv()`

## Notes

- By default, LoRA wraps linear layers whose names contain `query`, `key`, `value`, `dense`. Override via `lora_modules`.
- GPU recommended. HuggingFace models will download on first run; set `HF_HOME` to control cache.
- Outputs are written under `runs/fairllm/`. Best model saved at `best.pt`.
