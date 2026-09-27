"""3-class training pipeline (NORMAL / BACTERIA / VIRUS) — Phase 15b.

Self-contained on purpose: this file only depends on TensorFlow, NumPy,
pandas and the dataset itself, so it can be uploaded to Google Colab and
run there as-is (see ``train_v3_colab.ipynb``). It does NOT import the
local ``config`` module.

Design choices (documented, not accidental):

- **Labels** are integer-coded and alphabetical:
  ``BACTERIA = 0, NORMAL = 1, VIRUS = 2``.
- **Loss** : ``sparse_categorical_crossentropy`` with those integer
  labels (via ``ImageDataGenerator.flow_from_dataframe(class_mode="sparse")``).
  Sparse mode avoids materialising one-hot arrays on 5 800 images — same
  gradients, less memory.
- **Head** : ``Dense(3, softmax)``. The decision at inference is an
  ``argmax`` over the 3 probabilities — there is **no single threshold**
  anymore (the Phase 12 0.70 threshold applied to the binary model only).
- **Class imbalance** : balanced ``class_weight`` computed from the
  relabelled distribution (w_i = N / (C * count_i)).
- The **binary ``train.py`` is left untouched** for reference/rollback.

⚠️  Known limitation: the BACTERIA/VIRUS labels come from the Kaggle
**filename convention**, not a radiologist-confirmed diagnosis. The val
split also contains 0 VIRUS images — validation during training is weak
evidence; the real evaluation is the test split (Phase 15c).

Usage::

    python train_v3.py --dataset path/to/chest_xray --epochs 15 \
        --output chest_xray_model_v3.keras
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np  # noqa: F401 (kept for parity with train.py)
import pandas as pd
import tensorflow as tf

# ── 3-class configuration ──────────────────────────────────────────────
CLASSES: list[str] = ["BACTERIA", "NORMAL", "VIRUS"]  # alphabetical order
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE: tuple[int, int] = (224, 224)
BATCH_SIZE: int = 32
LEARNING_RATE: float = 1e-4
DROPOUT_RATE: float = 0.3
IMAGE_EXTS = {".jpeg", ".jpg", ".png"}


def derive_label(filename: str) -> str:
    """Derive the pneumonia type from a filename (see relabel_dataset.py).

    Raises ValueError on any name containing neither substring — a silent
    mislabel is worse than a loud failure.
    """
    lowered = filename.lower()
    if "bacteria" in lowered:
        return "BACTERIA"
    if "virus" in lowered:
        return "VIRUS"
    raise ValueError(
        f"Impossible de dériver la classe du fichier « {filename} » : "
        "le nom doit contenir « bacteria » ou « virus »."
    )


def build_label_dataframe(split_dir: Path, limit: int | None = None) -> pd.DataFrame:
    """Build the (filename, class) DataFrame for one split.

    Filenames are **relative to ``split_dir``** (e.g.
    ``PNEUMONIA/person1000_bacteria_2931.jpeg``) so they can be fed to
    ``flow_from_dataframe(directory=split_dir)``.
    """
    rows: list[tuple[str, str]] = []
    for folder_name in ("NORMAL", "PNEUMONIA"):
        folder = split_dir / folder_name
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.name.startswith(".") or not path.is_file():
                continue
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            label = "NORMAL" if folder_name == "NORMAL" else derive_label(path.name)
            rows.append((f"{folder_name}/{path.name}", label))
    df = pd.DataFrame(rows, columns=["filename", "class"])
    if limit is not None and len(df) > limit:
        df = df.sample(n=limit, random_state=42)
    return df


def compute_class_weights(labels: pd.Series) -> dict[int, float]:
    """Balanced class weights: w_i = N / (C * count_i)."""
    counts = Counter(labels)
    total = sum(counts.values())
    return {
        CLASS_TO_INDEX[label]: total / (len(CLASSES) * counts[label])
        for label in CLASSES
        if counts.get(label, 0) > 0
    }


def build_model_v3() -> tf.keras.Model:
    """Build the 3-class DenseNet121 transfer-learning model.

    Frozen DenseNet121 (ImageNet) + GAP + Dense(128, ReLU) + Dropout +
    Dense(3, softmax). Compiled with Adam and sparse_categorical_crossentropy.
    """
    base = tf.keras.applications.DenseNet121(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base.trainable = False  # transfer learning: only the head is trained

    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)

    model = tf.keras.Model(inputs=base.input, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(
    dataset_dir: Path,
    epochs: int,
    output_path: Path,
    quick: bool = False,
) -> None:
    """Build the generators, train, and save the model."""
    print("=" * 70)
    print("3-CLASS TRAINING (NORMAL / BACTERIA / VIRUS)")
    print("=" * 70)
    print(f"Dataset : {dataset_dir}")
    print(f"Classes : {CLASSES} (index {CLASS_TO_INDEX})")

    # ── Data ────────────────────────────────────────────────────────
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    if not train_dir.is_dir():
        raise SystemExit(f"Split « train » introuvable : {train_dir}")

    train_df = build_label_dataframe(train_dir, limit=128 if quick else None)
    print("\nDistribution d'entraînement (3 classes) :")
    for label in CLASSES:
        print(f"  {label:<10} {int((train_df['class'] == label).sum()):>6}")

    class_weights = compute_class_weights(train_df["class"])
    print("Class weights :", class_weights)

    train_gen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    eval_gen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255.0)

    train_flow = train_gen.flow_from_dataframe(
        train_df,
        directory=str(train_dir),
        x_col="filename",
        y_col="class",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        classes=CLASSES,
        shuffle=True,
        seed=42,
    )

    val_flow = None
    if not quick and val_dir.is_dir():
        val_df = build_label_dataframe(val_dir)
        if len(val_df) and val_df["class"].isin(CLASSES).all():
            val_flow = eval_gen.flow_from_dataframe(
                val_df,
                directory=str(val_dir),
                x_col="filename",
                y_col="class",
                target_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                class_mode="sparse",
                classes=CLASSES,
                shuffle=False,
            )
            print(f"\nValidation : {len(val_df)} images "
                  f"(⚠️ 0 VIRUS dans ce split — preuve faible).")

    # ── Model ───────────────────────────────────────────────────────
    print("\nConstruction du modèle ...")
    model = build_model_v3()
    model.summary()

    # ── Callbacks ───────────────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss" if val_flow is not None else "loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_path),
            monitor="val_loss" if val_flow is not None else "loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("\nDébut de l'entraînement ...")
    history = model.fit(
        train_flow,
        epochs=epochs,
        validation_data=val_flow,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # The checkpoint already saved the best weights; keep the final model
    # available too in case no improvement was detected.
    if not output_path.exists():
        try:
            model.save(str(output_path))
            print(f"Modèle final enregistré : {output_path}")
        except Exception as exc:
            print(f"Erreur lors de l'enregistrement du modèle : {exc}",
                  file=sys.stderr)

    print("\nTerminé. Dernière loss :", float(history.history["loss"][-1]))
    print(f"Modèle : {output_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraîne le classifieur 3 classes "
                    "(NORMAL / BACTERIA / VIRUS)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/chest_xray",
        help="Dossier contenant train/test/val (default: dataset/chest_xray).",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--output",
        type=str,
        default="model/chest_xray_model_v3.keras",
        help="Chemin du fichier .keras produit.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Test rapide : 128 images, 1 époque, sans validation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        train(
            dataset_dir=Path(args.dataset),
            epochs=1 if args.quick else args.epochs,
            output_path=Path(args.output),
            quick=args.quick,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
