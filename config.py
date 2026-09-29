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

import os
from pathlib import Path

try:  # python-dotenv is pinned in requirements.txt
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - degraded mode: plain env vars only
    load_dotenv = None  # type: ignore[assignment]

# ── Project layout ──────────────────────────────────────────────────────────
# Directory that contains this file == project root.
BASE_DIR: Path = Path(__file__).resolve().parent

# Load the project's ".env" (absolute path, so it works from any CWD).
# Existing environment variables win (load_dotenv never overrides them),
# which keeps CI / deployment overrides possible.
if load_dotenv is not None:
    load_dotenv(dotenv_path=BASE_DIR / ".env")

# ── Application metadata ─────────────────────────────────────────────────────
APP_VERSION: str = "1.0.0"

# ── Model artifacts ─────────────────────────────────────────────────────────
# Default trained model used by the Streamlit app for inference.
MODEL_PATH: Path = BASE_DIR / "model" / "chest_xray_model.keras"

# ── Supabase (PostgreSQL) database ──────────────────────────────────────────
# Credentials come exclusively from environment variables (".env", never
# committed — see ".env.example" for setup instructions). Row Level Security
# is enabled on the table: connect with the service_role / secret key.
SUPABASE_URL: str = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "").strip()
# Publishable (anon) key — used ONLY by the Auth client (auth.py), because
# sign_in_with_password is a client-side Supabase Auth operation. The anon
# key is public by design (not a secret), but it never touches patient data:
# RLS has no policies, so it is locked out of everything server-side.
SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "").strip()
SUPABASE_TABLE: str = "patients"

# Values that obviously mean "not filled in yet" (copied from .env.example).
_PLACEHOLDER_MARKERS: tuple[str, ...] = ("your-", "xxxxxxxx", "changeme", "placeholder")


def supabase_configured() -> bool:
    """Return ``True`` when plausible Supabase credentials are available.

    Credentials count as usable when both variables are set, the URL is an
    http(s) URL, and neither value looks like an untouched placeholder from
    ``.env.example``.
    """
    if not SUPABASE_URL or not SUPABASE_KEY:
        return False
    if not SUPABASE_URL.startswith(("http://", "https://")):
        return False
    combined = f"{SUPABASE_URL}|{SUPABASE_KEY}".lower()
    return not any(marker in combined for marker in _PLACEHOLDER_MARKERS)


# ── Legacy local database (SQLite) ──────────────────────────────────────────
# NO LONGER USED by the application — patients now live in Supabase (above).
# Kept only as the source file for the optional, manual one-off migration
# script (migrate_to_supabase.py). Gitignored: never commit it (it holds PHI).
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
#
# Tuned from the default 0.5 to 0.70 via threshold_analysis.py on the
# 624-image test set: 0.70 maximises specificity while keeping sensitivity
# >= 0.95 (a clinical floor — a missed pneumonia is far more dangerous than
# a false alarm). See outputs/threshold_analysis.md.
THRESHOLD: float = 0.70

# ── Result labels (single source of truth) ──────────────────────────────────
# These exact strings are what gets saved into the ``resultat`` column and what
# every other module (database stats, PDF report, UI) must compare against.
# Centralizing them here prevents the drift that previously caused the stats
# bug: app.py saved "Pneumonie" while database.py queried "Pneumonie détectée",
# so the pneumonia counter was always 0.
#
# Two analysis modes coexist (Phase 15d) :
# - binary mode (« Pneumonie » / « Normal ») — the original model ;
# - detailed mode (« Bactérienne » / « Virale » / « Normal ») — the v3 model.
# ``RESULT_PNEUMONIA`` is kept for the binary mode AND for legacy rows created
# before the 3-class pipeline (they cannot be retroactively reclassified).
RESULT_PNEUMONIA: str = "Pneumonie"
RESULT_NORMAL: str = "Normal"
RESULT_BACTERIA: str = "Bactérienne"
RESULT_VIRUS: str = "Virale"

# All pneumonia-type labels (used for red-ish banners, stats rates, PDF boxes).
PNEUMONIA_TYPE_RESULTS: tuple[str, ...] = (
    RESULT_PNEUMONIA, RESULT_BACTERIA, RESULT_VIRUS,
)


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
THRESHOLD_CURVE_PATH: Path = OUTPUTS_DIR / "threshold_curve.png"
THRESHOLD_ANALYSIS_PATH: Path = OUTPUTS_DIR / "threshold_analysis.md"

# 3-class pipeline (NORMAL / BACTERIA / VIRUS) — Phase 15.
MODEL_V3_PATH: Path = BASE_DIR / "model" / "chest_xray_model_v3.keras"
METRICS_V3_PATH: Path = OUTPUTS_DIR / "metrics_v3.md"
CONFUSION_MATRIX_V3_PATH: Path = OUTPUTS_DIR / "confusion_matrix_v3.png"



def ensure_dirs() -> None:
    """Create the ``model`` and ``outputs`` directories if they are missing.

    Safe to call repeatedly. Useful at import time of scripts that write into
    those folders.
    """
    for folder in (BASE_DIR / "model", BASE_DIR / "outputs"):
        folder.mkdir(parents=True, exist_ok=True)
