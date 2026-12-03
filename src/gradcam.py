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


def _build_grad_forward(model, layer_name: str):
    """Return a callable giving ``(conv_outputs, predictions)`` inside a tape.

    Keras 3 keeps a nested Functional model (EfficientNetB0 here) as a single
    node in the outer graph. A convolutional layer *inside* that backbone is
    therefore not connected to ``model.input`` in the outer graph, and
    ``keras.Model(model.input, inner_layer.output)`` raises::

        ValueError: Output with path `0` is not connected to `inputs`

    For that case the model is split into pre / feature / head parts. All three
    live in compatible graphs, so calling them in sequence inside a
    ``GradientTape`` gives a differentiable path from the feature maps to the
    class score.
    """
    import keras

    backbone = _get_backbone(model)

    if backbone is model:
        grad_model = keras.Model(
            model.input, [model.get_layer(layer_name).output, model.output]
        )
        return lambda batch: grad_model(batch, training=False)

    backbone_index = model.layers.index(backbone)
    layer = backbone.get_layer(layer_name)

    # Layers before the backbone (normally just the InputLayer).
    pre_layers = [
        lyr
        for lyr in model.layers[:backbone_index]
        if not isinstance(lyr, keras.layers.InputLayer)
    ]
    if pre_layers:
        x = model.input
        for lyr in pre_layers:
            x = lyr(x)
        pre_model = keras.Model(model.input, x)
    else:
        pre_model = None

    # Both outputs belong to the backbone graph, so this construction is valid.
    feature_model = keras.Model(backbone.input, [layer.output, backbone.output])

    # Rebuild the head on a fresh symbolic input; the original head tensors are
    # in the outer graph and cannot be mixed with backbone tensors directly.
    head_input = keras.Input(shape=backbone.output.shape[1:])
    x = head_input
    for lyr in model.layers[backbone_index + 1 :]:
        x = lyr(x)
    head_model = keras.Model(head_input, x)

    def forward(batch):
        x = pre_model(batch, training=False) if pre_model is not None else batch
        conv_outputs, features = feature_model(x, training=False)
        return conv_outputs, head_model(features, training=False)

    return forward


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
    forward = _build_grad_forward(model, layer_name)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = forward(img_array)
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
