"""Small helpers: seeding, JSON IO and environment reporting."""
from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and TensorFlow.  ``deterministic`` also requests deterministic ops
    (slower, and a few GPU ops then raise errors)."""
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def _default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def save_json(obj: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default, ensure_ascii=False), encoding="utf-8")
    return path


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment_info() -> dict:
    """Hardware/software configuration recorded with every trained model."""
    import tensorflow as tf

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "tensorflow": tf.__version__,
        "keras": getattr(tf.keras, "__version__", "unknown"),
        "numpy": np.__version__,
        "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        "in_colab": "google.colab" in sys.modules,
    }
    try:  # optional, avoids a hard dependency
        import pandas, sklearn, PIL

        info.update(pandas=pandas.__version__, scikit_learn=sklearn.__version__, pillow=PIL.__version__)
    except Exception:  # pragma: no cover
        pass
    return info
