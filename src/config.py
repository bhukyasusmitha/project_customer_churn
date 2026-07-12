"""Central configuration for the churn project.

Project paths and modelling defaults in one place, so the notebooks, training
scripts, and the app all read the same values.
"""
from __future__ import annotations

from pathlib import Path

# --- Project layout -------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

# --- Modelling defaults ---------------------------------------------------
RANDOM_STATE = 42
TARGET_COLUMN = "Churn"
TEST_SIZE = 0.2
