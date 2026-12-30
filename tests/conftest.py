import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pytest  # noqa: E402

from fixture_dataset import make_fixture_zip  # noqa: E402
from src import data  # noqa: E402


@pytest.fixture(scope="session")
def fixture_env(tmp_path_factory):
    """Synthetic 6-class dataset: extracted + scanned + manifest.  TEST FIXTURE ONLY."""
    tmp = tmp_path_factory.mktemp("fx")
    zp = make_fixture_zip(tmp / "fx.zip")
    ex = data.safe_extract(zp, tmp / "extracted")
    root, classes, cands = data.discover_class_root(ex, expected=6)
    scan = data.scan_images(root, classes)
    manifest, c2i, notes = data.build_manifest(scan, classes, 0.15, 0.15, seed=42)
    return {"tmp": tmp, "zip": zp, "extract": ex, "root": root, "classes": classes, "scan": scan,
            "manifest": manifest, "class_to_idx": c2i, "notes": notes}
