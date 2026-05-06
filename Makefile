.PHONY: help setup install train catalog detector-train run infer clean clean-data

VENV_DIR := .venv
PY := $(VENV_DIR)/bin/python
PIP := $(VENV_DIR)/bin/pip

BACKEND_DIR := backend
DATA_DIR ?= data
CHECKPOINT ?= $(BACKEND_DIR)/outputs/best_model.pt
PORT ?= 8000
DETECTOR_WEIGHTS ?= $(BACKEND_DIR)/outputs/yolo_signs.pt

help:
	@echo "Traffic Sign ADAS Demo"
	@echo ""
	@echo "Targets:"
	@echo "  make setup          Create venv + install deps"
	@echo "  make install        Install deps into existing venv"
	@echo "  make train          Train ResNet18 on GTSRB (writes backend/outputs/best_model.pt)"
	@echo "  make catalog        Build reference sign PNGs for UI"
	@echo "  make detector-train Train YOLO traffic-sign detector (TT100K → yolo_signs.pt)"
	@echo "  make run            Run web app at http://127.0.0.1:8000"
	@echo "  make infer IMAGE=...  Run CLI inference on a single image"
	@echo "  make clean          Remove venv + python caches"
	@echo ""
	@echo "Options (env vars):"
	@echo "  DATA_DIR=...        Dataset root (default: ./data)"
	@echo "  CHECKPOINT=...      Checkpoint path (default: backend/outputs/best_model.pt)"
	@echo "  PORT=...            Web server port (default: 8000)"
	@echo "  DETECTOR_WEIGHTS=... Detector weights path (default: backend/outputs/yolo_signs.pt)"
	@echo ""
	@echo "Examples:"
	@echo "  make setup && make train && make catalog && make run"
	@echo "  make detector-train   # (large download) better sign detection"
	@echo "  make infer IMAGE=/path/to/sign.jpg"

$(VENV_DIR)/bin/python:
	python3 -m venv $(VENV_DIR)

setup: $(VENV_DIR)/bin/python install

install: $(VENV_DIR)/bin/python
	$(PIP) install -r requirements.txt

train: $(VENV_DIR)/bin/python
	cd $(BACKEND_DIR) && SSL_CERT_FILE="$$("../$(PY)" -c 'import certifi; print(certifi.where())')" ../$(PY) -m traffic_adas.train --data-dir ../$(DATA_DIR)

catalog: $(VENV_DIR)/bin/python
	cd $(BACKEND_DIR) && SSL_CERT_FILE="$$("../$(PY)" -c 'import certifi; print(certifi.where())')" ../$(PY) scripts/build_sign_catalog.py --data-dir ../$(DATA_DIR)

detector-train: $(VENV_DIR)/bin/python
	cd $(BACKEND_DIR) && DETECTOR_WEIGHTS="../$(DETECTOR_WEIGHTS)" ../$(PY) scripts/train_detector_tt100k.py --out-weights "../$(DETECTOR_WEIGHTS)"

run: $(VENV_DIR)/bin/python
	cd $(BACKEND_DIR) && CHECKPOINT="../$(CHECKPOINT)" DETECTOR_WEIGHTS="../$(DETECTOR_WEIGHTS)" PORT="$(PORT)" ../$(PY) -m traffic_adas.main

infer: $(VENV_DIR)/bin/python
	@if [ -z "$(IMAGE)" ]; then echo "ERROR: provide IMAGE=/path/to/image"; exit 2; fi
	cd $(BACKEND_DIR) && CHECKPOINT="../$(CHECKPOINT)" ../$(PY) -m traffic_adas.infer --image "$(IMAGE)" --center-crop

clean:
	rm -rf $(VENV_DIR)
	rm -rf $(BACKEND_DIR)/__pycache__ $(BACKEND_DIR)/traffic_adas/__pycache__
	rm -rf **/__pycache__

