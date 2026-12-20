# Makefile for ISL Sign Language Translation (sign-slt)

PYTHON = .venv\Scripts\python.exe

.PHONY: help env smoke data features train eval demo test

help:
	@echo "Available commands:"
	@echo "  make smoke     - Run Phase 0 GPU forward-pass smoke test"
	@echo "  make data      - Run Phase 1 data verification and manifest creation"
	@echo "  make features  - Run Phase 2 feature extraction for all streams"
	@echo "  make train     - Run Phase 3/5 translation model training"
	@echo "  make eval      - Evaluate trained model on dev/test splits"
	@echo "  make demo      - Launch Gradio interactive web UI"
	@echo "  make test      - Run unit tests with pytest"

smoke:
	$(PYTHON) -m tests.test_shapes

data:
	$(PYTHON) -m src.data.clean
	$(PYTHON) -m src.data.make_splits

features:
	$(PYTHON) scripts/extract_features.py --config configs/laptop.yaml --stream K
	$(PYTHON) scripts/extract_features.py --config configs/laptop.yaml --stream V
	$(PYTHON) scripts/extract_features.py --config configs/laptop.yaml --stream H
	$(PYTHON) scripts/inspect_cache.py --config configs/laptop.yaml

train:
	$(PYTHON) -m src.train.train_translate --config configs/laptop.yaml --run runs/full_v1

eval:
	$(PYTHON) -m src.eval.evaluate --run runs/full_v1 --split test

demo:
	$(PYTHON) -m src.app.demo_gradio --ckpt runs/full_v1/best.pt

test:
	$(PYTHON) -m pytest tests/
