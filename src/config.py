"""Central configuration for the project.

Everything tunable lives in :class:`Config` so the notebook, tests and the Streamlit
app share one source of truth.  Setting the environment variable ``DOG120_SMOKE=1``
switches to a tiny, clearly separated smoke-test profile (separate data/artifact/report
folders, no ImageNet weights, a few epochs).  A smoke test only verifies that the code
runs; it is NOT a training run and its numbers are meaningless.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

# --- Requirement taken verbatim from the DataMites brief (PM-PR-0019) -------------
DATASET_URL = "https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/dog-breed-120.zip"
EXPECTED_NUM_CLASSES = 120  # "120 directories containing 120 dog breeds"

# Extensions the tf.data pipeline can decode (tf.io.decode_image: jpeg/png/gif/bmp).
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def find_project_root(start: Optional[Path] = None) -> Path:
    """Walk upwards from ``start`` until a folder containing ``src/config.py`` is found."""
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "src" / "config.py").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find the project root (a folder containing src/config.py). "
        "Run the notebook from inside the project folder or set PROJECT_ROOT manually."
    )


@dataclass
class Config:
    project_root: Path
    smoke: bool = False

    # data
    dataset_url: str = DATASET_URL
    expected_classes: int = EXPECTED_NUM_CLASSES
    manual_zip_path: Optional[str] = None  # fallback if download fails
    force_download: bool = False
    force_extract: bool = False
    max_per_class: Optional[int] = None  # only for quick experiments, never silently on
    # split
    seed: int = 42
    val_frac: float = 0.15
    test_frac: float = 0.15
    group_duplicates: bool = True  # keep exact-duplicate files in the same split
    # input pipeline
    img_size: int = 224
    batch_size: int = 32
    cache: str = "auto"  # "auto" | "memory" | "none"
    cache_limit_gb: float = 1.0  # aggregate RAM budget for auto-caching requested splits
    deterministic: bool = False
    augmentation_strength: float = 1.0
    class_weight_ratio_threshold: float = 1.5  # use class weights if max/min count > this
    # models
    backbone: str = "EfficientNetB0"  # or "MobileNetV2"
    weights: Optional[str] = "imagenet"
    dropout: float = 0.3
    baseline_epochs: int = 5
    baseline_lr: float = 1e-3
    head_epochs: int = 5
    head_lr: float = 1e-3
    finetune_epochs: int = 5
    finetune_lr: float = 1e-5
    finetune_layers: int = 40
    patience: int = 4
    lr_patience: int = 2
    mixed_precision: bool = True  # only takes effect when a GPU is present
    force_retrain: bool = False
    # inference
    top_k: int = 5
    confidence_threshold: float = 0.50
    margin_threshold: float = 0.15

    # derived folders (filled in __post_init__)
    data_dir: Path = field(init=False)
    zip_path: Path = field(init=False)
    extract_dir: Path = field(init=False)
    artifacts_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root)
        suffix = "_smoke" if self.smoke else ""
        self.data_dir = self.project_root / f"data{suffix}"
        self.zip_path = self.data_dir / "dog-breed-120.zip"
        self.extract_dir = self.data_dir / "extracted"
        self.artifacts_dir = self.project_root / f"artifacts{suffix}"
        self.reports_dir = self.project_root / f"reports{suffix}"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def manifest_path(self) -> Path:
        return self.artifacts_dir / "splits" / "dataset_manifest.csv"

    def make_dirs(self) -> None:
        for d in (self.data_dir, self.artifacts_dir, self.reports_dir, self.models_dir,
                  self.manifest_path.parent, self.reports_dir / "figures"):
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def make_config(project_root: Optional[Path] = None, **overrides) -> Config:
    """Build a :class:`Config`.  ``DOG120_SMOKE=1`` selects the smoke-test profile."""
    root = Path(project_root) if project_root else find_project_root()
    smoke = os.environ.get("DOG120_SMOKE", "0") == "1" or bool(overrides.pop("smoke", False))
    params: dict = {}
    if smoke:
        params.update(
            expected_classes=int(os.environ.get("DOG120_EXPECTED_CLASSES", "6")),
            manual_zip_path=os.environ.get("DOG120_SMOKE_ZIP"),
            img_size=96, batch_size=16, weights=None, baseline_epochs=3, head_epochs=2,
            finetune_epochs=2, finetune_layers=20, patience=2, lr_patience=1,
            cache="memory", mixed_precision=False,
        )
    params.update(overrides)
    return Config(project_root=root, smoke=smoke, **params)
