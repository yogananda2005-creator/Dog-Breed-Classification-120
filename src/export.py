"""Save deployment artifacts (model, class mapping, metadata, config) and optional TFLite export."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

from .data import clean_class_name
from .utils import environment_info, save_json


def save_deployment_artifacts(model, out_dir: Path, class_to_idx: dict, cfg, model_info: dict,
                              val_metrics: dict, test_metrics: Optional[dict] = None) -> Path:
    """Write model.keras, class_mapping.json, model_metadata.json, training_config.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    idx_to_class = {int(i): c for c, i in class_to_idx.items()}
    save_json({"class_to_idx": class_to_idx, "idx_to_class": idx_to_class,
               "idx_to_display": {i: clean_class_name(c) for i, c in idx_to_class.items()},
               "label_source": "sub-directory names, sorted alphabetically"}, out_dir / "class_mapping.json")
    meta = {"model_name": model_info.get("name"), "img_size": cfg.img_size, "num_classes": len(class_to_idx),
            "input": "float32 RGB pixels in [0,255], resized (squashed) to img_size x img_size",
            "selected_by": "validation top-1 accuracy (test set never used for selection)",
            "validation_metrics": val_metrics, "test_metrics": test_metrics,
            "model_info": {k: v for k, v in model_info.items() if k != "environment"},
            "environment": environment_info(), "smoke_test_profile": bool(cfg.smoke)}
    save_json(meta, out_dir / "model_metadata.json")
    save_json(cfg.to_dict(), out_dir / "training_config.json")
    return out_dir


def export_tflite(model, out_path: Path, sample: np.ndarray, atol: float = 1e-3) -> dict:
    """Convert to TFLite and verify against Keras on ``sample`` (1,H,W,3). Never raises."""
    out_path = Path(out_path)
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        out_path.write_bytes(converter.convert())
        interp = tf.lite.Interpreter(model_path=str(out_path))
        interp.allocate_tensors()
        i, o = interp.get_input_details()[0], interp.get_output_details()[0]
        interp.set_tensor(i["index"], sample.astype(i["dtype"]))
        interp.invoke()
        tfl = interp.get_tensor(o["index"])
        ref = model.predict(sample, verbose=0)
        diff = float(np.abs(tfl - ref).max())
        return {"status": "ok", "path": str(out_path), "size_mb": round(out_path.stat().st_size / 1e6, 2),
                "max_abs_diff_vs_keras": diff, "same_top1": bool(tfl.argmax() == ref.argmax()),
                "verified": diff <= atol}
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def smoke_test_saved_model(model_dir: Path, sample: np.ndarray) -> dict:
    """Reload the saved model and check it produces a valid probability vector."""
    m = tf.keras.models.load_model(Path(model_dir) / "model.keras", compile=False)
    p = m.predict(sample, verbose=0)[0]
    return {"output_dim": int(p.shape[0]), "sum": float(p.sum()), "min": float(p.min()), "max": float(p.max()),
            "ok": bool(abs(p.sum() - 1) < 1e-3 and p.min() >= 0 and p.max() <= 1)}
