"""Data generators for the Chest X-Ray Pneumonia dataset.

Previously this module hardcoded absolute ``C:\\Users\\OUISSAL\\...`` paths and
magic numbers. It now reads everything from :mod:`config`, so it runs on any
machine that has the dataset under ``dataset/chest_xray/``.

Usage (training / evaluation)::

    from preprocess import train_data, test_data, val_data
"""
from __future__ import annotations

from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config

# ── Image data generators ───────────────────────────────────────────────────
# TRAIN: augmentation + rescale (augmentation helps generalization on a small,
# imbalanced dataset).
train_datagen = ImageDataGenerator(
    rescale=config.RESCALE,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
)

# TEST / VAL: only rescale — never augment data used for evaluation.
test_datagen = ImageDataGenerator(rescale=config.RESCALE)


def _flow(datagen: ImageDataGenerator, directory, shuffle: bool = True):
    """Create a ``flow_from_directory`` batch generator.

    Parameters
    ----------
    datagen:
        Configured :class:`ImageDataGenerator`.
    directory:
        Path to a folder structured as ``class_name/image.*``.
    shuffle:
        Keep ``True`` for training, ``False`` for test/val so that predictions
        stay aligned with ground-truth labels during evaluation.

    Returns
    -------
    tensorflow.keras.preprocessing.image.DirectoryIterator
    """
    return datagen.flow_from_directory(
        str(directory),
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode="binary",
        shuffle=shuffle,
    )


# ── Ready-to-use generators ─────────────────────────────────────────────────
train_data = _flow(train_datagen, config.TRAIN_DIR, shuffle=True)
test_data = _flow(test_datagen, config.TEST_DIR, shuffle=False)

# Validation generator (optional — only built if the val folder exists).
val_data = _flow(test_datagen, config.VAL_DIR, shuffle=False) if config.VAL_DIR.exists() else None

# ── Verification ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Train classes:", train_data.class_indices)
    print("Train samples :", train_data.samples)
    print("Test samples  :", test_data.samples)
    if val_data is not None:
        print("Val samples   :", val_data.samples)
