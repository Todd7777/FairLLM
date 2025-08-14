PY=python3
PKG=fairllm

.PHONY: install dev quickstart synth train lint

install:
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e .

dev:
	$(PY) -m pip install -r requirements.txt

synth:
	mkdir -p data
	$(PY) -m fairllm.cli make_synth --out data/synth.csv --n 1000 --p_spur 0.8

quickstart: synth
	fairllm train --config examples/quickstart.yaml

train:
	fairllm train --dataset_csv data/synth.csv --max_epochs 1 --batch_size 8 --model_name bert-base-uncased

lint:
	@echo "No linters configured."
