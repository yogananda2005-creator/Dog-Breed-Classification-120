import zipfile

import numpy as np
import pytest

from src import data
from src.config import DATASET_URL, EXPECTED_NUM_CLASSES


def test_brief_constants():
    assert DATASET_URL == "https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/dog-breed-120.zip"
    assert EXPECTED_NUM_CLASSES == 120


def test_discovery_finds_nested_root_and_classes(fixture_env):
    assert len(fixture_env["classes"]) == 6
    assert fixture_env["root"].name == "images"  # nested wrapper folder discovered, not hard-coded


def test_wrong_class_count_stops_with_diagnostic(fixture_env):
    with pytest.raises(data.DatasetLayoutError) as e:
        data.verify_class_count(fixture_env["root"], fixture_env["classes"], 120)
    assert "Expected 120" in str(e.value) and "Sample class folders" in str(e.value)


def test_scan_detects_corrupt_unsupported_and_duplicates(fixture_env):
    rep = data.build_dataset_report(fixture_env["scan"], fixture_env["classes"])
    assert rep["n_unsupported"] == 1
    assert rep["n_unreadable"] == 1
    assert rep["duplicates"]["duplicate_groups"] == 1 and rep["duplicates"]["redundant_files"] == 1
    assert rep["n_images_readable"] == 6 * 24 + 1 + 1  # +png +duplicate


def test_unsafe_zip_blocked(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="path traversal"):
        data.safe_extract(bad, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_extract_is_skipped_when_valid_and_force_redoes(fixture_env, capsys):
    data.safe_extract(fixture_env["zip"], fixture_env["extract"])
    assert "skipping" in capsys.readouterr().out
    data.safe_extract(fixture_env["zip"], fixture_env["extract"], force=True)
    assert "Extracted" in capsys.readouterr().out


def test_class_mapping_consistency(fixture_env):
    m, c2i = fixture_env["manifest"], fixture_env["class_to_idx"]
    assert sorted(c2i.values()) == list(range(len(c2i)))
    assert all(c2i[c] == l for c, l in zip(m.class_name, m.label))
    assert list(c2i) == sorted(c2i)  # alphabetical, deterministic


def test_splits_reproducible_disjoint_and_complete(fixture_env):
    s = fixture_env["scan"]
    classes = fixture_env["classes"]
    m1, _, _ = data.build_manifest(s, classes, 0.15, 0.15, seed=42)
    m2, _, _ = data.build_manifest(s, classes, 0.15, 0.15, seed=42)
    m3, _, _ = data.build_manifest(s, classes, 0.15, 0.15, seed=7)
    assert m1.equals(m2)
    assert not m1.split.equals(m3.split)
    sets = {k: set(g.path) for k, g in m1.groupby("split")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    for split in ("train", "val", "test"):
        assert m1[m1.split == split].label.nunique() == 6  # every class in every split


def test_exact_duplicates_never_cross_splits(fixture_env):
    m = fixture_env["manifest"]
    per_hash = m.groupby("sha256").split.nunique()
    assert (per_hash == 1).all()


def test_exact_duplicates_across_classes_never_cross_splits(fixture_env):
    scan = fixture_env["scan"].copy()
    first_two = scan.groupby("class_name", sort=True).head(1)
    paths = first_two.path.tolist()
    shared_hash = "shared-exact-duplicate-hash"
    scan.loc[scan.path.isin(paths), "sha256"] = shared_hash

    manifest, _, _ = data.build_manifest(scan, fixture_env["classes"], 0.15, 0.15, seed=42)

    assert manifest.loc[manifest.sha256 == shared_hash, "split"].nunique() == 1
    assert all(manifest[manifest.split == split].label.nunique() == 6
               for split in ("train", "val", "test"))


def test_small_class_is_handled_explicitly(fixture_env):
    s = fixture_env["scan"]
    s = s[~((s.class_name == fixture_env["classes"][1]) & (s.path.str.extract(r"img_(\d+)")[0].astype(float) > 1))]
    m, _, notes = data.build_manifest(s, fixture_env["classes"], 0.15, 0.15, seed=1)
    assert any("only 2" in n for n in notes)
    assert set(m[m.class_name == fixture_env["classes"][1]].split) == {"train"}


def test_manifest_reuse_and_columns(fixture_env, tmp_path):
    p = tmp_path / "m.csv"
    a, _, _ = data.load_or_create_manifest(fixture_env["scan"], fixture_env["classes"], p, 0.15, 0.15, 42)
    b, _, notes = data.load_or_create_manifest(fixture_env["scan"], fixture_env["classes"], p, 0.15, 0.15, 42)
    assert any("Reused" in n for n in notes)
    assert list(b.columns) == ["path", "class_name", "label", "width", "height", "split", "sha256"]
    assert np.array_equal(a.split.values, b.split.values)


def test_manifest_with_cross_split_duplicates_is_rebuilt(fixture_env, tmp_path):
    p = tmp_path / "m.csv"
    original, _, _ = data.load_or_create_manifest(
        fixture_env["scan"], fixture_env["classes"], p, 0.15, 0.15, 42
    )
    duplicate_hash = original.groupby("sha256").size().loc[lambda counts: counts > 1].index[0]
    duplicate_rows = original.index[original.sha256 == duplicate_hash]
    original.loc[duplicate_rows[0], "split"] = "test" if original.loc[duplicate_rows[0], "split"] != "test" else "train"
    original.to_csv(p, index=False)

    rebuilt, _, notes = data.load_or_create_manifest(
        fixture_env["scan"], fixture_env["classes"], p, 0.15, 0.15, 42
    )

    assert rebuilt.groupby("sha256").split.nunique().max() == 1
    assert any("splits exact duplicates" in note for note in notes)
    assert list(tmp_path.glob("m.*.bak.csv"))
