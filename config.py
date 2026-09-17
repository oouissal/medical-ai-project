"""Centralized configuration for the Medical AI project.

All hardcoded paths and magic numbers live here so that the rest of the
codebase never has to duplicate them. Every path is resolved relative to the
project root (this file's directory), which means the app works no matter what
the current working directory is — fixing the previous hardcoded
``C:\\Users\\...`` paths that broke portability.

Import this module instead of redefining constants::

    import config
    model = tf.keras.models.load_model(config.MODEL_PATH)
"""

from __future__ import annotations

from pathlib import Path

# ── Project layout ──────────────────────────────────────────────────────────
# Directory that contains this file == project root.
BASE_DIR: Path = Path(__file__).resolve().parent

# ── Model artifacts ─────────────────────────────────────────────────────────
# Default trained model used by the Streamlit app for inference.
MODEL_PATH: Path = BASE_DIR / "model" / "chest_xray_model.keras"

# ── Database ────────────────────────────────────────────────────────────────
# SQLite database file (gitignored — must never be committed: it holds PHI).
DB_PATH: Path = BASE_DIR / "patients.db"

# ── Dataset (Kaggle "Chest X-Ray Images (Pneumonia)") ──────────────────────
# The dataset is gitignored — download it via the README instructions.
DATASET_DIR: Path = BASE_DIR / "dataset" / "chest_xray"
TRAIN_DIR: Path = DATASET_DIR / "train"
TEST_DIR: Path = DATASET_DIR / "test"
VAL_DIR: Path = DATASET_DIR / "val"

# ── Image / model input parameters ──────────────────────────────────────────
# Spatial size the model expects (DenseNet121 input).
IMG_SIZE: int = 224
# Number of color channels (RGB X-rays).
IMG_CHANNELS: int = 3
# Batch size used for training/evaluation generators.
BATCH_SIZE: int = 32
# Pixel rescaling factor applied to every image (maps 0-255 -> 0-1).
RESCALE: float = 1.0 / 255.0

# ── Inference parameters ────────────────────────────────────────────────────
# Decision threshold on the sigmoid output. A probability > THRESHOLD is
# classified as PNEUMONIA. Kept here so it can be tuned without touching
# application logic.
THRESHOLD: float = 0.5

# ── Result labels (single source of truth) ──────────────────────────────────
# These exact strings are what gets saved into the ``resultat`` column and what
# every other module (database stats, PDF report, UI) must compare against.
# Centralizing them here prevents the drift that previously caused the stats
# bug: app.py saved "Pneumonie" while database.py queried "Pneumonie détectée",
# so the pneumonia counter was always 0.
RESULT_PNEUMONIA: str = "Pneumonie"
RESULT_NORMAL: str = "Normal"


# ── Training parameters ─────────────────────────────────────────────────────
# Maximum number of training epochs (EarlyStopping may stop sooner).
EPOCHS: int = 15
# Learning rate for the Adam optimizer.
LEARNING_RATE: float = 1e-4
# Dropout rate in the classification head.
DROPOUT_RATE: float = 0.3
# Size of the dense layer in the classification head.
DENSE_UNITS: int = 128

# Where a freshly trained model is written (Phase 4) — deliberately distinct
# from MODEL_PATH so the original model is never overwritten.
NEW_MODEL_PATH: Path = BASE_DIR / "model" / "chest_xray_model_v2.keras"

# ── Outputs (evaluation reports, plots) ─────────────────────────────────────
# Gitignored. Created on demand by config.ensure_dirs().
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
METRICS_PATH: Path = OUTPUTS_DIR / "metrics.md"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"



def ensure_dirs() -> None:
    """Create the ``model`` and ``outputs`` directories if they are missing.

    Safe to call repeatedly. Useful at import time of scripts that write into
    those folders.
    """
    for folder in (BASE_DIR / "model", BASE_DIR / "outputs"):
        folder.mkdir(parents=True, exist_ok=True)
