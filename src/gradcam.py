"""Grad-CAM for Keras models.

Grad-CAM weights the channels of a late convolutional feature map by the average gradient of the
class score with respect to that map.  The heatmap shows which regions *influenced the score*; it
does not prove the model "reasons" like a person, nor that the prediction is correct.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import tensorflow as tf

keras = tf.keras


def find_last_conv_layer(model: keras.Model) -> str:
    """Name of the last layer with a 4-D (batch, h, w, channels) output and spatial size > 1.

    Works for flat-graph models (our transfer model: ``top_activation`` for EfficientNetB0,
    ``out_relu`` for MobileNetV2) and for the baseline CNN (``relu4``/``pool4``)."""
    for layer in reversed(model.layers):
        shape = getattr(layer, "output", None)
        shape = getattr(shape, "shape", None)
        if shape is not None and len(shape) == 4 and (shape[1] or 0) > 1 and not isinstance(
                layer, (keras.layers.InputLayer, keras.layers.Dropout)):
            return layer.name
    raise ValueError("No 4-D convolutional feature map found in this model - Grad-CAM unsupported.")


def validate_layer(model: keras.Model, layer_name: str) -> keras.layers.Layer:
    try:
        layer = model.get_layer(layer_name)
    except ValueError as exc:
        raise ValueError(f"Layer '{layer_name}' is not a top-level layer of this model "
                         "(nested sub-models are not supported).") from exc
    if len(layer.output.shape) != 4:
        raise ValueError(f"Layer '{layer_name}' output shape {layer.output.shape} is not 4-D (b,h,w,c).")
    return layer


def gradcam_heatmap(model: keras.Model, img: np.ndarray, class_idx: Optional[int] = None,
                    layer_name: Optional[str] = None) -> tuple[np.ndarray, int, float]:
    """Return (heatmap in [0,1] at feature-map resolution, class index used, class probability).

    ``img`` is one image shaped (H, W, 3) with float pixels in [0, 255] (the model input scale).
    """
    layer_name = layer_name or find_last_conv_layer(model)
    layer = validate_layer(model, layer_name)
    grad_model = keras.Model(model.inputs, [layer.output, model.output])
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x, training=False)
        preds = tf.cast(preds, tf.float32)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, int(class_idx), float(preds[0, class_idx])


def overlay_heatmap(img: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """Resize the heatmap to the image and blend it.  Returns (heatmap_rgb, overlay) as uint8."""
    import matplotlib

    h, w = img.shape[:2]
    cam_r = tf.image.resize(cam[..., None], (h, w), method="bilinear").numpy()[..., 0]
    heat = (matplotlib.colormaps["jet"](cam_r)[..., :3] * 255).astype("uint8")
    base = np.clip(img, 0, 255).astype("uint8")
    overlay = ((1 - alpha) * base + alpha * heat).astype("uint8")
    return heat, overlay
