"""Grad-CAM explainability for the Chest X-Ray Pneumonia classifier.

Grad-CAM (Gradient-weighted Class Activation Mapping) produces a coarse
heatmap of the regions of the input image that most influenced the model's
prediction. For a DenseNet121-based binary classifier, we hook the activation
right after the last convolutional block (``relu`` layer, the activation of
``conv5_block16_2_conv``) and weight its feature maps by the gradient of the
predicted class score with respect to each channel.

This module is self-contained and reusable:

    from gradcam import make_gradcam_heatmap, overlay_heatmap
    heatmap = make_gradcam_heatmap(model, img_array)
    overlay = overlay_heatmap(pil_image, heatmap)

The returned ``overlay`` is a PIL image (the original X-ray with the heatmap
blended on top), ready to display in Streamlit or save to a PDF.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import tensorflow as tf
from PIL import Image

import config

# Default target layer: the activation of the last conv block of DenseNet121.
DEFAULT_TARGET_LAYER: str = "relu"


def _find_target_layer(model: tf.keras.Model, name: str) -> str:
    """Return the name of a valid convolutional-feature layer to hook.

    Tries the requested ``name`` first; if it does not exist, falls back to the
    last layer whose output is a 4D feature map (HxWxC).
    """
    layer_names = {layer.name for layer in model.layers}
    if name in layer_names:
        return name
    for layer in reversed(model.layers):
        shape = getattr(layer.output, "shape", None)
        if shape is not None and len(shape) == 4:
            return layer.name
    raise ValueError("Aucune couche convolutive 4D trouvee pour Grad-CAM.")


def make_gradcam_heatmap(
    model: tf.keras.Model,
    img_array: np.ndarray,
    target_layer_name: str = DEFAULT_TARGET_LAYER,
    class_index: Optional[int] = None,
) -> np.ndarray:
    """Compute a Grad-CAM heatmap for a single preprocessed image.

    Parameters
    ----------
    model:
        The trained Keras model (DenseNet121 + head, binary or 3-class).
    img_array:
        Preprocessed input of shape ``(1, H, W, 3)`` (rescaled to 0-1).
    target_layer_name:
        Name of the layer whose feature map is used for the heatmap.
    class_index:
        Which output class to explain. ``None`` (default) explains the
        sigmoid score for single-output models and the **argmax** class
        for multi-class models (batch size 1 assumed).

    Returns
    -------
    np.ndarray
        Heatmap of shape ``(H_feat, W_feat)`` with values in ``[0, 1]``.
    """
    target_layer_name = _find_target_layer(model, target_layer_name)

    # Sub-model that outputs the target feature map and the final prediction.
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer_name).output, model.output],
    )

    # Keras 3 emits a cosmetic UserWarning about input-structure mismatch when
    # a raw tensor is fed to a model built with a named Input layer. The call
    # still works correctly; we silence just that warning to keep logs clean.
    with warnings.catch_warnings(), tf.GradientTape() as tape:
        warnings.filterwarnings("ignore", message=".*structure of.*inputs.*")
        conv_outputs, predictions = grad_model(img_array, training=False)
        if class_index is not None:
            # Explain a specific output class (3-class mode).
            score = predictions[:, int(class_index)]
        elif predictions.shape[-1] == 1:
            # Binary sigmoid: the score is the PNEUMONIA probability; used
            # for both classes so the heatmap always highlights the
            # influential regions regardless of the label.
            score = predictions[:, 0]
        else:
            # Multi-class: explain the predicted (argmax) class.
            predicted = tf.argmax(predictions, axis=-1)[0]
            score = predictions[:, predicted]

    grads = tape.gradient(score, conv_outputs)               # (1, Hf, Wf, C)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))     # (C,)
    conv_outputs = conv_outputs[0]                            # (Hf, Wf, C)
    weighted = conv_outputs @ pooled_grads[..., tf.newaxis]  # (Hf, Wf, 1)
    weighted = weighted[..., 0]

    heatmap = tf.maximum(weighted, 0) / (tf.reduce_max(weighted) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> Image.Image:
    """Blend a Grad-CAM heatmap over the original PIL image.

    The heatmap is resized to the image size, colored with a jet-like colormap,
    and blended with ``alpha`` transparency.
    """
    heatmap_resized = np.array(
        Image.fromarray(np.uint8(255 * heatmap)).resize(image.size, Image.BILINEAR)
    )
    colored = _jet_colormap(heatmap_resized)
    base = np.array(image.convert("RGB"))
    blended = np.uint8(base * (1 - alpha) + colored * alpha)
    return Image.fromarray(blended)


def _jet_colormap(gray: np.ndarray) -> np.ndarray:
    """Map a ``[0,255]`` grayscale array to a jet-style RGB colormap."""
    x = gray.astype(np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.uint8(rgb * 255.0)


def generate_gradcam(
    model: tf.keras.Model,
    image: Image.Image,
    img_size: int = config.IMG_SIZE,
    class_index: Optional[int] = None,
) -> Optional[Image.Image]:
    """End-to-end Grad-CAM for a Streamlit upload.

    Preprocesses ``image`` exactly like the inference path in ``app.py``
    (resize to ``img_size`` / 255), computes the heatmap, and returns the
    overlay PIL image. Returns ``None`` if anything fails so the caller can
    degrade gracefully without crashing the app.

    Parameters
    ----------
    class_index:
        Output class to explain; ``None`` uses the model's own default
        (sigmoid score for binary, argmax for multi-class).
    """
    try:
        arr = np.array(image.resize((img_size, img_size)).convert("RGB")) / 255.0
        arr = np.expand_dims(arr, axis=0)
        heatmap = make_gradcam_heatmap(model, arr, class_index=class_index)
        return overlay_heatmap(image, heatmap)
    except Exception:
        # Explainability is a nice-to-have; never break the app because of it.
        return None