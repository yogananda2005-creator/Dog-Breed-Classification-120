"""tf.data input pipeline, augmentation and class weights."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

AUTOTUNE = tf.data.AUTOTUNE


def find_tf_undecodable(paths: Sequence[str]) -> list[tuple[str, str]]:
    """Return (path, error) for files that PIL could open but TensorFlow cannot decode
    (e.g. CMYK JPEGs).  They are excluded from the manifest so training never crashes."""
    bad = []
    for p in paths:
        try:
            tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        except Exception as exc:  # tf.errors.InvalidArgumentError and friends
            bad.append((p, type(exc).__name__))
    return bad


def build_augmentation(strength: float = 1.0, seed: Optional[int] = 42) -> tf.keras.Sequential:
    """Modest, breed-preserving augmentation (applied to TRAIN only).

    Horizontal flip is label-preserving for dogs; rotation/zoom/contrast are small so coat
    pattern, ear shape and muzzle proportions - the cues that identify breeds - survive.
    No vertical flip, no strong colour shifts (coat colour is a breed cue).
    """
    k = tf.keras.layers
    return tf.keras.Sequential([
        k.RandomFlip("horizontal", seed=seed),
        k.RandomRotation(0.04 * strength, seed=seed),
        k.RandomZoom(0.10 * strength, seed=seed),
        k.RandomContrast(0.10 * strength, seed=seed),
    ], name="augmentation")


def _load(path, label, size: int):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)  # RGB, drops alpha
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (size, size), method="bilinear")  # squash (keeps whole image)
    return tf.saturate_cast(tf.round(img), tf.uint8), label


def should_cache(n_images: int, size: int, limit_gb: float, mode: str) -> bool:
    """Return whether ``n_images`` resized uint8 images fit the selected cache policy."""
    if mode == "none":
        return False
    if mode == "memory":
        return True
    return n_images * size * size * 3 < limit_gb * 1e9  # uint8 bytes


def make_dataset(paths: Sequence[str], labels: Sequence[int], img_size: int, batch_size: int,
                 training: bool, augmentation: Optional[tf.keras.Sequential] = None,
                 cache: bool = False, seed: int = 42, deterministic: bool = False) -> tf.data.Dataset:
    """Images are float32 in [0, 255]; each model rescales internally.

    Validation/test datasets are never shuffled, augmented or error-skipped, so predictions
    line up 1:1 with the manifest rows.
    """
    ds = tf.data.Dataset.from_tensor_slices((np.asarray(paths, dtype=str), np.asarray(labels, dtype=np.int32)))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    opts = tf.data.Options()
    opts.deterministic = bool(deterministic or not training)
    ds = ds.with_options(opts)
    ds = ds.map(lambda p, y: _load(p, y, img_size), num_parallel_calls=AUTOTUNE, deterministic=opts.deterministic)
    if training:
        ds = ds.ignore_errors()  # belt and braces; the manifest already excludes bad files
    if cache:
        ds = ds.cache()  # uint8 after resize: ~150 KB/image at 224 px
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    if training and augmentation is not None:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def make_splits_datasets(manifest, cfg, splits=("train", "val")) -> dict:
    """Build datasets for the requested splits only (the test split is built on demand)."""
    out = {}
    aug = build_augmentation(cfg.augmentation_strength, cfg.seed)
    subsets = {name: manifest[manifest.split == name] for name in splits}
    cache = should_cache(sum(len(sub) for sub in subsets.values()), cfg.img_size,
                         cfg.cache_limit_gb, cfg.cache)
    for name in splits:
        sub = subsets[name]
        train = name == "train"
        out[name] = make_dataset(
            sub.abs_path, sub.label, cfg.img_size, cfg.batch_size, training=train,
            augmentation=aug if train else None,
            cache=cache,
            seed=cfg.seed, deterministic=cfg.deterministic)
    return out


def compute_class_weights(train_labels: Sequence[int], num_classes: int,
                          ratio_threshold: float = 1.5) -> tuple[Optional[dict], dict]:
    """'Balanced' weights computed from TRAIN labels only; used only if imbalance is meaningful.

    Returns (weights or None, info).  ``ratio_threshold`` is a documented heuristic: when
    max/min class count <= threshold the classes are considered balanced enough.
    """
    counts = np.bincount(np.asarray(train_labels), minlength=num_classes)
    nonzero = counts[counts > 0]
    ratio = float(nonzero.max() / nonzero.min())
    info = {"max_over_min_ratio": ratio, "threshold": ratio_threshold, "used": ratio > ratio_threshold}
    if not info["used"]:
        return None, info
    classes = np.arange(num_classes)
    present = classes[counts > 0]
    w = compute_class_weight("balanced", classes=present, y=np.asarray(train_labels))
    weights = {int(c): 1.0 for c in classes}
    weights.update({int(c): float(x) for c, x in zip(present, w)})
    return weights, info
