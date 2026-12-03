"""Grad-CAM and Grad-CAM++ for Keras 3 models.

Both methods produce a coarse heatmap over the last convolutional feature map.
Grad-CAM++ uses second/third-order gradients to weight the channels, which the
2025-2026 plant-disease literature reports as more localised/consistent than
plain Grad-CAM. We expose both so the app can compare them side by side.
"""
from __future__ import annotations

import cv2
import numpy as np

# EfficientNetB0 names its last convolutional block 'top_activation' (the
# activated output of 'top_conv'). Fallbacks cover other backbones.
_CONV_LAYER_CANDIDATES = (
    "top_activation",
    "top_conv",
    "block7a_activation",
    "block7a_project_conv",
)


def _get_backbone(model):
    """Return the nested pretrained backbone if the model wraps one."""
    try:
        import keras
    except ImportError:  # pragma: no cover
        return model
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    return model


def find_last_conv_layer(model) -> str:
    """Best-effort resolution of the last convolutional layer name."""
    backbone = _get_backbone(model)
    for name in _CONV_LAYER_CANDIDATES:
        try:
            backbone.get_layer(name)
            return name
        except Exception:
            pass
    try:
        import keras
    except ImportError:  # pragma: no cover
        keras = None
    if keras is not None:
        for layer in reversed(backbone.layers):
            if isinstance(layer, keras.layers.Conv2D):
                return layer.name
    raise ValueError("Could not find a convolutional layer for Grad-CAM.")


def _build_grad_model(model, layer_name: str):
    import keras

    backbone = _get_backbone(model)
    try:
        layer = backbone.get_layer(layer_name)
    except Exception:
        layer = model.get_layer(layer_name)
    return keras.Model(model.input, [layer.output, model.output])


def compute_heatmap(
    model,
    img_array: np.ndarray,
    layer_name: str | None = None,
    pred_index: int | None = None,
    method: str = "gradcam++",
) -> tuple[np.ndarray, int]:
    """Compute a normalised [0, 1] heatmap.

    Parameters
    ----------
    model : keras.Model
        The trained classifier.
    img_array : np.ndarray
        Preprocessed batch of shape ``(1, H, W, 3)``.
    layer_name : str, optional
        Convolutional layer to explain. Auto-detected when omitted.
    pred_index : int, optional
        Class to explain. Defaults to the model's top prediction.
    method : {"gradcam", "gradcam++"}
        Attribution variant.

    Returns
    -------
    (heatmap, class_index)
    """
    import tensorflow as tf

    layer_name = layer_name or find_last_conv_layer(model)
    grad_model = _build_grad_model(model, layer_name)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        if pred_index is None:
            pred_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError(
            "Gradients are None. Make sure the chosen layer is connected to the model output."
        )

    conv = conv_outputs[0]
    grads = grads[0]

    if method == "gradcam++":
        grads2 = tf.square(grads)
        grads3 = grads2 * grads
        sum_activations = tf.reduce_sum(conv, axis=(0, 1))
        eps = 1e-7
        alpha = grads2 / (
            2.0 * grads2 + sum_activations[None, None, :] * grads3 + eps
        )
        weights = tf.reduce_sum(alpha * tf.maximum(grads, 0.0), axis=(0, 1))
    elif method == "gradcam":
        weights = tf.reduce_mean(grads, axis=(0, 1))
    else:
        raise ValueError(f"Unknown Grad-CAM method: {method!r}")

    cam = tf.reduce_sum(weights[None, None, :] * conv, axis=-1)
    cam = tf.maximum(cam, 0.0).numpy()

    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.astype(np.float32), int(pred_index)


def overlay_heatmap(
    rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize a heatmap to the image and blend it over the leaf.

    Returns ``(overlay_rgb, heatmap_rgb)``.
    """
    h, w = rgb.shape[:2]
    cam = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam), colormap)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(heat_rgb * alpha + rgb * (1.0 - alpha))
    return overlay, heat_rgb
