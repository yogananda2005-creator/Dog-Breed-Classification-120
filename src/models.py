"""Model definitions: from-scratch baseline CNN and an ImageNet transfer-learning model."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

keras = tf.keras
L = keras.layers


def maybe_enable_mixed_precision(enabled: bool) -> bool:
    """Enable mixed_float16 only when a GPU is present.

    float16 halves memory and speeds up tensor cores, but its narrow range can underflow
    gradients (Keras applies automatic loss scaling) and the softmax must stay float32 -
    our heads set ``dtype='float32'`` on the output layer for that reason.  On CPU float16
    is slower, so it is skipped.
    """
    if enabled and tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
        return True
    keras.mixed_precision.set_global_policy("float32")
    return False


def build_baseline_cnn(num_classes: int, img_size: int, dropout: float = 0.4) -> keras.Model:
    """Small 4-block CNN trained from scratch (the reference point for transfer learning)."""
    inputs = keras.Input((img_size, img_size, 3), name="image")
    x = L.Rescaling(1.0 / 255, name="rescale")(inputs)
    for i, filters in enumerate((32, 64, 128, 256), start=1):
        x = L.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = L.BatchNormalization(name=f"bn{i}")(x)
        x = L.Activation("relu", name=f"relu{i}")(x)
        x = L.MaxPooling2D(name=f"pool{i}")(x)
    x = L.GlobalAveragePooling2D(name="gap")(x)
    x = L.Dropout(dropout, name="dropout")(x)
    outputs = L.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)
    return keras.Model(inputs, outputs, name="baseline_cnn")


def build_transfer_model(num_classes: int, img_size: int, backbone: str = "EfficientNetB0",
                         weights: Optional[str] = "imagenet", dropout: float = 0.3):
    """ImageNet backbone + GAP + BN + dropout + softmax head.

    The backbone is wired into ONE flat graph (not a nested sub-model) so layer-level tools such
    as Grad-CAM can reach the last convolutional feature map directly.
    Input: float32 pixels in [0, 255]; EfficientNet rescales internally and MobileNetV2 gets an
    explicit rescale to [-1, 1] here.
    """
    inputs = keras.Input((img_size, img_size, 3), name="image")
    if backbone == "EfficientNetB0":
        x, ctor = inputs, keras.applications.EfficientNetB0
    elif backbone == "MobileNetV2":
        x, ctor = L.Rescaling(1 / 127.5, offset=-1.0, name="mnv2_rescale")(inputs), keras.applications.MobileNetV2
    else:
        raise ValueError("backbone must be 'EfficientNetB0' or 'MobileNetV2'")
    try:
        base = ctor(include_top=False, weights=weights, input_tensor=x)
    except Exception as exc:
        if weights == "imagenet":
            raise RuntimeError(
                "Could not load ImageNet weights (usually no internet access). Fix the network, or "
                "explicitly set Config.weights=None to train from random init (expect much lower accuracy)."
            ) from exc
        raise
    base.trainable = False
    h = L.GlobalAveragePooling2D(name="gap")(base.output)
    h = L.BatchNormalization(name="head_bn")(h)
    h = L.Dropout(dropout, name="head_dropout")(h)
    outputs = L.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(h)
    model = keras.Model(inputs, outputs, name=f"{backbone.lower()}_classifier")
    return model, base


def unfreeze_top_layers(base: keras.Model, n_layers: int) -> int:
    """Unfreeze the last ``n_layers`` of the backbone, keeping BatchNorm layers frozen.

    Frozen BN keeps ImageNet running statistics: with small batches and a tiny learning rate,
    updating them destabilises fine-tuning.  Returns the number of unfrozen weight tensors.
    """
    base.trainable = True
    layers = base.layers
    for layer in layers[:-n_layers]:
        layer.trainable = False
    for layer in layers[-n_layers:]:
        layer.trainable = not isinstance(layer, L.BatchNormalization)
    return sum(len(l.trainable_weights) for l in layers)


def compile_model(model: keras.Model, lr: float, num_classes: int) -> None:
    k = min(5, num_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k, name="top5")],
    )


def model_stats(model: keras.Model, saved_path: Optional[Path] = None) -> dict:
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(model.count_params())
    stats = {"total_params": total, "trainable_params": trainable, "non_trainable_params": total - trainable}
    if saved_path and Path(saved_path).exists():
        stats["model_size_mb"] = round(os.path.getsize(saved_path) / 1e6, 2)
    return stats
