"""Evaluation pipeline for the Chest X-Ray Pneumonia classifier.

Loads a trained Keras model, runs it over the **test** split, and reports the
full set of clinical metrics: accuracy, precision, recall, F1, AUC, and a
confusion matrix. **Sensitivity (recall for the PNEUMONIA class)** is
highlighted as the key clinical metric, because in pneumonia screening a
false negative (missed pneumonia) is far more dangerous than a false positive.

Results are written to ``outputs/metrics.md`` and a confusion-matrix plot to
``outputs/confusion_matrix.png``.

Usage (evaluates the default model from config.MODEL_PATH)::

    python evaluate.py

Evaluate a different model file (e.g. the v2 from train.py)::

    python evaluate.py --model model/chest_xray_model_v2.keras
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

import config
from preprocess import test_data


# Class index mapping (matches flow_from_directory alphabetical order).
NORMAL_IDX = 0
PNEUMONIA_IDX = 1
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def load_model(model_path: Path) -> tf.keras.Model:
    """Load a Keras model with a clear error on failure."""
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")
    try:
        return tf.keras.models.load_model(str(model_path))
    except Exception as exc:
        raise RuntimeError(f"Impossible de charger le modèle {model_path} : {exc}") from exc


def predict_on_test(model: tf.keras.Model) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the model over the whole test set (no shuffling).

    Returns
    -------
    y_true : np.ndarray
        Ground-truth labels (0=NORMAL, 1=PNEUMONIA).
    y_prob : np.ndarray
        Raw sigmoid probabilities for the PNEUMONIA class.
    y_pred : np.ndarray
        Binary predictions using config.THRESHOLD.
    """
    # test_data was built with shuffle=False in preprocess.py, so predictions
    # stay aligned with .classes ground truth.
    probs = model.predict(test_data, verbose=1).ravel()
    y_true = np.asarray(test_data.classes, dtype=np.int32)
    y_prob = probs.astype(np.float32)
    y_pred = (y_prob > config.THRESHOLD).astype(np.int32)
    return y_true, y_prob, y_pred


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute the full metric bundle.

    `sensitivity` == recall for the PNEUMONIA class ( clinically critical ).
    `specificity` == recall for the NORMAL class (true negative rate).
    """
    cm = confusion_matrix(y_true, y_pred, labels=[NORMAL_IDX, PNEUMONIA_IDX])
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),  # == sensitivity
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
        # clinical breakdown
        "sensitivity": tp / (tp + fn) if (tp + fn) else 0.0,   # PNEUMONIA recall
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,   # NORMAL recall
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "n_test": int(len(y_true)),
    }


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    """Render and save the confusion matrix as a PNG (matplotlib).

    Falls back to a no-op (with a warning) if matplotlib is not installed,
    so the rest of the evaluation still works.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not installed; skipping confusion-matrix plot.",
              file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Test Set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    try:
        fig.savefig(str(out_path), dpi=120)
        print(f"Confusion matrix plot saved to: {out_path}")
    except Exception as exc:
        print(f"WARNING: could not save plot: {exc}", file=sys.stderr)
    finally:
        plt.close(fig)


def write_report(model_path: Path, m: dict, report_text: str, out_path: Path) -> None:
    """Write a Markdown metrics report to ``out_path``."""
    lines = [
        f"# Model Evaluation Report",
        "",
        f"**Model:** `{model_path}`",
        f"**Test set size:** {m['n_test']} images",
        f"**Decision threshold:** {config.THRESHOLD}",
        "",
        "## Headline clinical metric",
        "",
        f"> **Sensitivity (PNEUMONIA recall) = {m['sensitivity']:.4f}** "
        f"({m['tp']} of {m['tp'] + m['fn']} pneumonia cases detected)",
        "",
        "In pneumonia screening, sensitivity is the most important metric: a "
        "false negative (missed pneumonia) is far more dangerous than a false "
        "positive.",
        "",
        "## Overall metrics",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Accuracy    | {m['accuracy']:.4f} |",
        f"| Precision   | {m['precision']:.4f} |",
        f"| Recall      | {m['recall']:.4f} |",
        f"| F1-score    | {m['f1']:.4f} |",
        f"| AUC-ROC     | {m['auc']:.4f} |",
        f"| Sensitivity | {m['sensitivity']:.4f} |",
        f"| Specificity | {m['specificity']:.4f} |",
        "",
        "## Confusion matrix",
        "",
        f"|              | Pred NORMAL | Pred PNEUMONIA |",
        f"|---|---|---|",
        f"| **Actual NORMAL**    | {m['tn']} (TN) | {m['fp']} (FP) |",
        f"| **Actual PNEUMONIA** | {m['fn']} (FN) | {m['tp']} (TP) |",
        "",
        "- **TP:** pneumonia correctly detected",
        "- **FN:** pneumonia missed (clinically critical)",
        "- **FP:** normal flagged as pneumonia",
        "- **TN:** normal correctly identified",
        "",
        "## Per-class classification report",
        "",
        "```",
        report_text,
        "```",
        "",
        f"_Generated by `evaluate.py`._",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Metrics report saved to: {out_path}")


def evaluate(model_path: Path) -> dict:
    """Run the full evaluation pipeline and write outputs.

    Returns the metrics dict (also printed to stdout).
    """
    config.ensure_dirs()

    print("=" * 70)
    print(f"Loading model: {model_path}")
    model = load_model(model_path)

    print(f"Running inference on {test_data.samples} test images...")
    y_true, y_prob, y_pred = predict_on_test(model)

    m = compute_metrics(y_true, y_prob, y_pred)
    report_text = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, zero_division=0
    )

    # Console summary
    print("\n" + "=" * 70)
    print("TEST SET METRICS")
    print("=" * 70)
    print(report_text)
    print(f"AUC-ROC     : {m['auc']:.4f}")
    print(f"Sensitivity : {m['sensitivity']:.4f}  (PNEUMONIA recall - KEY metric)")
    print(f"Specificity : {m['specificity']:.4f}  (NORMAL recall)")
    print(f"Confusion   : TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")
    print("=" * 70)

    # Outputs
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    save_confusion_matrix_plot(cm, config.CONFUSION_MATRIX_PATH)
    write_report(model_path, m, report_text, config.METRICS_PATH)

    return m


def _parse_args() -> Path:
    """Parse CLI args and return the model path to evaluate."""
    parser = argparse.ArgumentParser(
        description="Evaluate the Chest X-Ray Pneumonia classifier on the test set."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(config.MODEL_PATH),
        help=f"Path to the .keras model to evaluate (default: {config.MODEL_PATH}).",
    )
    return Path(parser.parse_args().model)


if __name__ == "__main__":
    model_arg = _parse_args()
    try:
        evaluate(model_path=model_arg)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
