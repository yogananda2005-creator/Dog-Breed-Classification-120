"""SYNTHETIC TEST FIXTURE - used only to verify that the code runs.

This is NOT the dog-breed dataset and nothing produced from it is a real result.  It mimics the
structure of the real ZIP (one folder per class) and deliberately injects the problems the
validation stage must detect: an exact duplicate, a corrupt JPEG, a non-image file and a PNG.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BREEDS = ["alpha_hound", "beta_terrier", "gamma_spaniel", "delta_setter", "epsilon_collie", "zeta_pointer"]


def _img(cls: int, rng: np.random.Generator, size: int) -> Image.Image:
    hue = np.array([[220, 60, 60], [60, 200, 60], [60, 60, 220], [220, 200, 60], [200, 60, 200], [60, 200, 200]])[cls % 6]
    arr = np.clip(hue + rng.normal(0, 25, (size, size, 3)), 0, 255).astype("uint8")
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    k = cls % 3
    box = [size // 4, size // 4, 3 * size // 4, 3 * size // 4]
    (d.ellipse, d.rectangle, d.polygon)[k](box if k < 2 else [(size // 2, size // 5), (size // 5, 4 * size // 5), (4 * size // 5, 4 * size // 5)],
                                           fill=tuple(255 - hue))
    return im


def make_fixture_zip(zip_path: Path, n_classes: int = 6, per_class: int = 24, seed: int = 0,
                     wrapper: str = "dog-breed-120/images") -> Path:
    rng = np.random.default_rng(seed)
    work = Path(zip_path).parent / "_fixture_src"
    work.mkdir(parents=True, exist_ok=True)
    names = (BREEDS * 30)[:n_classes] if n_classes <= 6 else [f"breed_{i:03d}" for i in range(n_classes)]
    root = work / wrapper
    for ci, name in enumerate(names):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            size = int(rng.integers(64, 140))
            _img(ci, rng, size).save(d / f"img_{i:03d}.jpg", quality=92)
    first = root / names[0]
    (first / "img_000_copy.jpg").write_bytes((first / "img_000.jpg").read_bytes())  # exact duplicate
    (first / "broken.jpg").write_bytes(b"this is not a real jpeg" * 20)               # corrupt
    (first / "notes.txt").write_text("not an image")                                  # unsupported
    _img(0, rng, 80).save(first / "extra.png")                                        # png is fine
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(work.rglob("*")):
            zf.write(p, p.relative_to(work).as_posix())
    return zip_path
