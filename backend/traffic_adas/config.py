"""Paths shared by training, inference, and the API server."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
ASSETS_DIR = BACKEND_ROOT / "assets"
SIGN_CATALOG_DIR = ASSETS_DIR / "sign_catalog"
DEFAULT_DATA_DIR = Path(os.environ.get("GTSRB_DATA_DIR", str(REPO_ROOT / "data")))
DEFAULT_OUTPUT_DIR = Path(os.environ.get("GTSRB_OUTPUT_DIR", str(BACKEND_ROOT / "outputs")))
DEFAULT_CHECKPOINT = Path(os.environ.get("CHECKPOINT", str(DEFAULT_OUTPUT_DIR / "best_model.pt")))
