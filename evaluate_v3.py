"""3-class evaluation pipeline (NORMAL / BACTERIA / VIRUS) — Phase 15c.

Evaluates ``model/chest_xray_model_v3.keras`` (trained with ``train_v3.py``,
typically on Colab) on the **test** split and reports:

- top-1 accuracy,
- per-class precision / recall / F1,
- macro and weighted averages,
- a 3×3 confusion matrix (saved as a PNG),
- per-class support (image counts).

**No decision threshold applies anymore** — the model outputs 3 softmax
probabilities and the prediction is the ``argmax``. This replaces the
Phase 12 single-threshold (0.70) tuning, which belonged to the binary
model only.

The class order follows ``train_v3.CLASSES`` (BACTERIA=0, NORMAL=1,
VIRUS=2); the Colab training used the very same script, so the indices
match.

⚠️  Known limitation: the BACTERIA/VIRUS ground truth comes from the
Kaggle **filename convention**, not a radiologist-confirmed diagnosis.

Usage::

    python evaluate_v3.py [--model model/chest_xray_model_v3.keras]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import config
from train_v3 import (BATCH_SIZE, CLASSES, CLASS_TO_INDEX, IMG_SIZE,
                      build_label_dataframe)


def load_model(model_path: Path) -> tf.keras.Model:
    """Load a Keras model with a clear error on failure."""
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")
    try:
        return tf.keras.models.load_model(str(model_path))
    except Exception as exc:
        raise RuntimeError(
            f"Impossible de charger le modèle {model_path} : {exc}"
        ) from exc


def predict_on_test(model: tf.keras.Model, test_dir: Path):
    """Run the model over the whole test set (no shuffling).

    Returns
    -------
    y_true : np.ndarray (integer labels, same order as CLASSES)
    y_prob : np.ndarray (N, 3) softmax probabilities
    y_pred : np.ndarray (N,) argmax predictions
    """
    test_df = build_label_dataframe(test_dir)
    print(f"Test : {len(test_df)} images, "
          f"{test_df['class'].value_counts().to_dict()}")

    eval_gen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255.0
    )
    test_flow = eval_gen.flow_from_dataframe(
        test_df,
        directory=str(test_dir),
        x_col="filename",
        y_col="class",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        classes=CLASSES,
        shuffle=False,
    )

    probs = model.predict(test_flow, verbose=1)
    y_prob = np.asarray(probs, dtype=np.float32)
    y_pred = np.argmax(y_prob, axis=1).astype(np.int32)
    y_true = np.asarray(test_flow.classes, dtype=np.int32)
    return y_true, y_prob, y_pred


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    """Render and save the 3×3 confusion matrix as a PNG (matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not installed; skipping matrix plot.",
              file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Test Set, 3 classes)")
    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black",
                    fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    try:
        fig.savefig(str(out_path), dpi=120)
        print(f"Confusion matrix plot saved to: {out_path}")
    except Exception as exc:
        print(f"WARNING: could not save plot: {exc}", file=sys.stderr)
    finally:
        plt.close(fig)


def write_report(model_path: Path, y_true: np.ndarray, y_pred: np.ndarray,
                 cm: np.ndarray, out_path: Path) -> None:
    """Write the 3-class Markdown metrics report to ``out_path``."""
    top1 = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0
    )
    lines = [
        "# 3-Class Model Evaluation Report (v3)",
        "",
        f"**Model:** `{model_path}`",
        f"**Test set size:** {len(y_true)} images",
        f"**Decision rule:** argmax over 3 softmax probabilities "
        f"(no threshold — see Phase 15c).",
        "",
        "> ⚠️ Les étiquettes BACTERIA/VIRUS proviennent de la convention de "
        "nommage du dataset Kaggle, pas d'un diagnostic radiologique confirmé.",
        "",
        f"## Top-1 accuracy : {top1:.4f}",
        "",
        "## Classification report",
        "",
        "```",
        report.strip(),
        "```",
        "",
        "## Confusion matrix (rows = actual, columns = predicted)",
        "",
        "| Actual \\ Predicted | " + " | ".join(CLASSES) + " |",
        "|---|" + "---|" * len(CLASSES),
    ]
    for i, label in enumerate(CLASSES):
        cells = " | ".join(str(cm[i, j]) for j in range(len(CLASSES)))
        lines.append(f"| **{label}** | {cells} |")
    lines += [
        "",
        "## Class balance (test)",
        "",
    ]
    for idx, label in enumerate(CLASSES):
        lines.append(f"- {label}: {int((y_true == idx).sum())} images")
    lines += [
        "",
        f"_Generated by `evaluate_v3.py`._",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Metrics report saved to: {out_path}")


def evaluate(model_path: Path) -> None:
    """Run the full 3-class evaluation and write outputs."""
    config.ensure_dirs()

    print("=" * 70)
    print(f"Loading model: {model_path}")
    model = load_model(model_path)
    if model.output_shape != (None, len(CLASSES)):
        raise RuntimeError(
            f"Sortie inattendue {model.output_shape} : le modèle doit "
            f"produire {len(CLASSES)} probabilités (softmax 3 classes)."
        )

    test_dir = config.DATASET_DIR / "test"
    if not test_dir.is_dir():
        raise SystemExit(f"Split « test » introuvable : {test_dir}")

    y_true, y_prob, y_pred = predict_on_test(model, test_dir)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))

    report_text = classification_report(
        y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0
    )

    print("\n" + "=" * 70)
    print("3-CLASS TEST SET METRICS")
    print("=" * 70)
    print(report_text)
    print(f"Top-1 accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(f"{'':>10} " + " ".join(f"{c:>8}" for c in CLASSES))
    for i, label in enumerate(CLASSES):
        row = " ".join(f"{cm[i, j]:>8}" for j in range(len(CLASSES)))
        print(f"{label:>10} {row}")
    print("=" * 70)

    save_confusion_matrix_plot(cm, config.CONFUSION_MATRIX_V3_PATH)
    write_report(model_path, y_true, y_pred, cm, config.METRICS_V3_PATH)


def _parse_args() -> Path:
    """Parse CLI args and return the model path to evaluate."""
    parser = argparse.ArgumentParser(
        description="Evaluate the 3-class model on the test set."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(config.MODEL_V3_PATH),
        help=f"Path to the .keras model (default: {config.MODEL_V3_PATH}).",
    )
    return Path(parser.parse_args().model)


if __name__ == "__main__":
    model_arg = _parse_args()
    try:
        evaluate(model_path=model_arg)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
