"""Inference: load saved model + class mapping, validate input, return top-k with warnings."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from .config import IMAGE_EXTENSIONS
from .utils import load_json

OOD_NOTE = ("Softmax confidence is NOT a reliable out-of-distribution detector: a photo of a cat, a "
            "wolf or a breed outside these classes can still receive a high score.")
MIN_SIDE = 32  # pixels; smaller images are rejected as unusable


class DogBreedPredictor:
    """Load once, predict many times.

    ``model_dir`` must contain ``model.keras``, ``class_mapping.json`` and ``model_metadata.json``
    (written by :func:`src.export.save_deployment_artifacts`).
    """

    def __init__(self, model_dir: Union[str, Path], confidence_threshold: float = 0.50,
                 margin_threshold: float = 0.15):
        d = Path(model_dir)
        for f in ("model.keras", "class_mapping.json", "model_metadata.json"):
            if not (d / f).exists():
                raise FileNotFoundError(f"Missing {f} in {d}. Run the export section of the notebook first.")
        self.model = tf.keras.models.load_model(d / "model.keras", compile=False)
        mapping = load_json(d / "class_mapping.json")
        self.idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}
        self.display_names = {int(k): v for k, v in mapping.get("idx_to_display", {}).items()} or self.idx_to_class
        self.metadata = load_json(d / "model_metadata.json")
        self.img_size = int(self.metadata["img_size"])
        self.num_classes = len(self.idx_to_class)
        if self.model.output_shape[-1] != self.num_classes:
            raise ValueError("Model output size does not match the class mapping.")
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

    # -- input handling ---------------------------------------------------------------
    def load_image(self, source) -> Image.Image:
        """Accept a path, bytes, file-like object (e.g. Streamlit upload) or PIL image."""
        if isinstance(source, Image.Image):
            im = source
        else:
            if isinstance(source, (str, Path)):
                p = Path(source)
                if not p.exists():
                    raise ValueError(f"File not found: {p}")
                if p.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ValueError(f"Unsupported file type '{p.suffix}'. Use one of {sorted(IMAGE_EXTENSIONS)}.")
                data = p.read_bytes()
            elif isinstance(source, (bytes, bytearray)):
                data = bytes(source)
            elif hasattr(source, "read"):
                data = source.read()
            else:
                raise ValueError(f"Unsupported input type: {type(source).__name__}")
            if not data:
                raise ValueError("The file is empty.")
            try:
                im = Image.open(io.BytesIO(data))
                im.load()
            except (UnidentifiedImageError, OSError, SyntaxError) as exc:
                raise ValueError(f"The file could not be read as an image ({type(exc).__name__}).") from exc
        if min(im.size) < MIN_SIDE:
            raise ValueError(f"Image too small ({im.size[0]}x{im.size[1]}); minimum side is {MIN_SIDE}px.")
        return im.convert("RGB")

    def preprocess(self, im: Image.Image) -> np.ndarray:
        arr = tf.convert_to_tensor(np.asarray(im, dtype=np.uint8))
        arr = tf.image.resize(arr, (self.img_size, self.img_size), method="bilinear")
        return tf.cast(tf.round(arr), tf.uint8).numpy().astype("float32")  # matches the training pipeline

    # -- prediction --------------------------------------------------------------------
    def _warnings(self, probs: np.ndarray) -> list[str]:
        order = np.argsort(-probs)
        top1, top2 = probs[order[0]], probs[order[1]]
        w = []
        if top1 < self.confidence_threshold:
            w.append(f"Low confidence ({top1:.0%} < {self.confidence_threshold:.0%} heuristic threshold): "
                     "treat this prediction as uncertain.")
        if top1 - top2 < self.margin_threshold:
            w.append(f"Ambiguous: top-2 breeds are within {self.margin_threshold:.0%} of each other.")
        w.append(OOD_NOTE)
        return w

    def predict(self, source, k: int = 5) -> dict:
        try:
            im = self.load_image(source)
        except ValueError as exc:
            return {"status": "error", "error": str(exc), "top_k": [], "warnings": []}
        x = self.preprocess(im)[None]
        probs = self.model.predict(x, verbose=0)[0].astype("float64")
        order = np.argsort(-probs)[: min(k, self.num_classes)]
        return {"status": "ok", "error": "", "image_size": im.size,
                "top_k": [{"label": int(i), "breed": self.idx_to_class[int(i)],
                           "display_name": self.display_names[int(i)], "probability": float(probs[i])}
                          for i in order],
                "warnings": self._warnings(probs), "probabilities": probs}

    def predict_batch(self, paths, k: int = 5, csv_path: Union[str, Path, None] = None) -> pd.DataFrame:
        rows = []
        for p in paths:
            r = self.predict(p, k)
            row = {"path": str(p), "status": r["status"], "error": r["error"]}
            for rank, item in enumerate(r["top_k"], 1):
                row[f"top{rank}_breed"], row[f"top{rank}_prob"] = item["breed"], round(item["probability"], 6)
            row["low_confidence"] = any(w.startswith(("Low confidence", "Ambiguous")) for w in r["warnings"])
            rows.append(row)
        df = pd.DataFrame(rows)
        if csv_path:
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv_path, index=False)
        return df
