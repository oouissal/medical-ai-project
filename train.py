"""Training pipeline for the Chest X-Ray Pneumonia classifier.

Builds a model whose architecture matches the existing saved
``model/chest_xray_model.keras`` (DenseNet121 base frozen +
GlobalAveragePooling2D + Dense(128) + Dropout + Dense(1, sigmoid)), compiles it
with ``binary_crossentropy`` and Adam, handles the ~3:1 class imbalance via
``class_weight``, and trains with ``EarlyStopping`` + ``ModelCheckpoint``.

The trained model is written to :data:`config.NEW_MODEL_PATH`
(``model/chest_xray_model_v2.keras``) so the original model is **never**
overwritten and the two can be compared.

Usage
-----
Full training (CPU may be slow)::

    python train.py

Quick smoke test (1 epoch, ~200 images, no val)::

    python train.py --quick

Override the number of epochs::

    python train.py --epochs 10
"""
from __future__ import annotations

import argparse
import sys
from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

import config
from preprocess import train_data, test_data, val_data


def build_model() -> tf.keras.Model:
    """Build the DenseNet121-based binary classifier.

    Architecture matches the existing saved model so a newly trained model is
directly comparable (same input size, same head)::

        Input(224, 224, 3)
          -> DenseNet121(include_top=False, weights='imagenet')  [frozen]
          -> GlobalAveragePooling2D
          -> Dense(config.DENSE_UNITS)        # 128
          -> Dropout(config.DROPOUT_RATE)      # 0.3
          -> Dense(1, sigmoid)

    Returns
    -------
    tf.keras.Model
        Compiled, ready to ``fit``.
    """
    inputs = tf.keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, config.IMG_CHANNELS))

    base = tf.keras.applications.DenseNet121(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
    )
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(config.DENSE_UNITS, activation="relu")(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="pneumonia_densenet121")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def compute_class_weights(generator) -> dict:
    """Compute class_weight dict from a generator's class distribution.

    The dataset is imbalanced (~3:1 PNEUMONIA vs NORMAL). Weighting the
minority class higher prevents the model from ignoring it.
Formula: w_i = N / (num_classes * count_i).
    """
    labels = np.asarray(generator.classes)
    num_classes = len(generator.class_indices)
    total = len(labels)
    weights = {}
    for cls_idx in range(num_classes):
        count = int(np.sum(labels == cls_idx))
        weights[cls_idx] = float(total) / (num_classes * count) if count else 1.0
    return weights


def train(epochs: int, quick: bool = False) -> tf.keras.Model:
    """Run training and save the resulting model to config.NEW_MODEL_PATH."""
    config.ensure_dirs()

    print("=" * 70)
    print("Building model...")
    model = build_model()
    model.summary(expand_nested=False)

    if quick:
        print("\n[QUICK MODE] Using a small subset (~200 training images, 1 epoch).")
        from tensorflow.keras.preprocessing.image import ImageDataGenerator

        bounded_datagen = ImageDataGenerator(rescale=config.RESCALE)
        train_gen = bounded_datagen.flow_from_directory(
            str(config.TRAIN_DIR),
            target_size=(config.IMG_SIZE, config.IMG_SIZE),
            batch_size=config.BATCH_SIZE,
            class_mode="binary",
            shuffle=True,
        )
        train_gen.n = min(train_gen.n, 200)
        val_gen = None
        fit_epochs = 1
    else:
        train_gen = train_data
        val_gen = val_data
        fit_epochs = epochs

    class_weight = compute_class_weights(train_gen)
    print(f"\nClass indices: {train_gen.class_indices}")
    print(f"Class weights: {class_weight}")

    monitor_metric = "val_loss" if val_gen is not None else "loss"
    callbacks = [
        EarlyStopping(monitor=monitor_metric, patience=3, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=str(config.NEW_MODEL_PATH), monitor=monitor_metric, save_best_only=True, verbose=1),
    ]

    print(f"\nStarting training for up to {fit_epochs} epoch(s)...")
    fit_kwargs = {"epochs": fit_epochs, "callbacks": callbacks, "class_weight": class_weight}
    if val_gen is not None:
        fit_kwargs["validation_data"] = val_gen

    model.fit(train_gen, **fit_kwargs)

    try:
        model.save(str(config.NEW_MODEL_PATH))
        print(f"\nModel saved to: {config.NEW_MODEL_PATH}")
    except Exception as exc:
        print(f"Failed to save model: {exc}", file=sys.stderr)
        raise

    return model


def _parse_args() -> Tuple[int, bool]:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train the Chest X-Ray Pneumonia classifier (DenseNet121).")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help=f"Maximum epochs (default: {config.EPOCHS}).")
    parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch on a ~200-image subset (fast, CPU-friendly).")
    args = parser.parse_args()
    return args.epochs, args.quick


if __name__ == "__main__":
    epochs_arg, quick_arg = _parse_args()
    train(epochs=epochs_arg, quick=quick_arg)
