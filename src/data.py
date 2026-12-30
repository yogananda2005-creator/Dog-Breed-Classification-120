"""Dataset acquisition, safe extraction, discovery, validation, manifest and splits.

Design rules
------------
* The downloaded ZIP and its extraction are treated as immutable: nothing is deleted or
  modified.  All derived information goes into a manifest CSV under ``artifacts/``.
* The directory layout is *discovered*, never hard-coded.
* Labels come from directory names (sorted alphabetically -> integer ids).
* Exact duplicate files (SHA-256) are reported, kept, and (by default) assigned to the same
  split so they cannot leak across train/validation/test.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from PIL import Image

from .config import IMAGE_EXTENSIONS


class DatasetDownloadError(RuntimeError):
    pass


class DatasetLayoutError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- download
def format_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def download_zip(url: str, dest: Path, force: bool = False, timeout: int = 60,
                 chunk_size: int = 1 << 20) -> Path:
    """Download ``url`` to ``dest`` unless it already exists (and is a valid ZIP)."""
    dest = Path(dest)
    if dest.exists() and not force:
        if zipfile.is_zipfile(dest):
            print(f"ZIP already present: {dest} ({format_bytes(dest.stat().st_size)}) - skipping download.")
            return dest
        print(f"Existing file is not a valid ZIP, re-downloading: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dog-breed-120-capstone/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done, last_pct, t0 = 0, -1, time.time()
            print(f"Downloading {url}\n  expected size: {format_bytes(total) if total else 'unknown'}")
            while True:
                block = resp.read(chunk_size)
                if not block:
                    break
                fh.write(block)
                done += len(block)
                pct = int(done * 100 / total) if total else int(done / (1 << 20)) // 25
                if pct != last_pct and (not total or pct % 5 == 0):
                    last_pct = pct
                    rate = done / max(time.time() - t0, 1e-6)
                    print(f"  {format_bytes(done)}" + (f" / {format_bytes(total)} ({pct}%)" if total else "")
                          + f"  {format_bytes(rate)}/s")
        part.replace(dest)
    except Exception as exc:
        if part.exists():
            part.unlink()
        raise DatasetDownloadError(
            f"Could not download the dataset ({type(exc).__name__}: {exc}).\n"
            "Fallback: download the ZIP manually in a browser from\n"
            f"  {url}\n"
            "then set MANUAL_ZIP_PATH in the notebook (or Config.manual_zip_path) to that file, "
            f"or place it at {dest}."
        ) from exc
    if not zipfile.is_zipfile(dest):
        raise DatasetDownloadError(f"Downloaded file is not a valid ZIP archive: {dest}")
    print(f"Downloaded {dest} ({format_bytes(dest.stat().st_size)})")
    return dest


def acquire_zip(url: str, dest: Path, manual_zip: Optional[str] = None, force: bool = False) -> Path:
    """Use a manual ZIP if supplied, otherwise download (only if missing)."""
    if manual_zip:
        p = Path(manual_zip).expanduser()
        if not p.exists() or not zipfile.is_zipfile(p):
            raise DatasetDownloadError(f"MANUAL_ZIP_PATH does not point to a valid ZIP file: {p}")
        print(f"Using manually supplied ZIP: {p} ({format_bytes(p.stat().st_size)})")
        return p
    return download_zip(url, dest, force=force)


# ---------------------------------------------------------------------------- extraction
_MARKER = ".extract_ok.json"


def safe_extract(zip_path: Path, dest: Path, force: bool = False) -> Path:
    """Extract ``zip_path`` into ``dest`` rejecting path traversal and symlink members."""
    import json

    zip_path, dest = Path(zip_path), Path(dest)
    marker = dest / _MARKER
    sig = {"zip_name": zip_path.name, "zip_size": zip_path.stat().st_size}
    if marker.exists() and not force:
        try:
            saved = json.loads(marker.read_text())
            if all(saved.get(k) == v for k, v in sig.items()):
                print(f"Valid extraction already present in {dest} - skipping (use force to redo).")
                return dest
        except Exception:
            pass
    dest.mkdir(parents=True, exist_ok=True)
    base = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for info in members:  # validate everything before writing anything
            target = (base / info.filename).resolve()
            if base != target and base not in target.parents:
                raise ValueError(f"Unsafe path in ZIP (path traversal blocked): {info.filename!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symlink member blocked in ZIP: {info.filename!r}")
        n = 0
        for info in members:
            if info.filename.startswith("__MACOSX/") or info.filename.endswith(".DS_Store"):
                continue
            zf.extract(info, base)
            n += not info.is_dir()
    marker.write_text(json.dumps({**sig, "files": n}))
    print(f"Extracted {n} files into {dest}")
    return dest


# ----------------------------------------------------------------------------- discovery
def _is_hidden(name: str) -> bool:
    return name.startswith(".") or name.startswith("__")


def _has_images(directory: Path) -> bool:
    for _, _, files in os.walk(directory):
        if any(Path(f).suffix.lower() in IMAGE_EXTENSIONS for f in files):
            return True
    return False


def directory_tree(root: Path, max_depth: int = 3, max_entries: int = 12) -> str:
    """Compact text tree used in diagnostics."""
    root = Path(root)
    lines = [str(root)]

    def walk(d: Path, depth: int, prefix: str):
        if depth > max_depth:
            return
        try:
            entries = sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        except OSError:
            return
        for e in entries[:max_entries]:
            lines.append(f"{prefix}{e.name}{'/' if e.is_dir() else ''}")
            if e.is_dir():
                walk(e, depth + 1, prefix + "    ")
        if len(entries) > max_entries:
            lines.append(f"{prefix}... ({len(entries) - max_entries} more)")

    walk(root, 1, "    ")
    return "\n".join(lines)


def discover_class_root(extract_dir: Path, expected: Optional[int] = None) -> tuple[Path, list[str], list[dict]]:
    """Find the folder whose sub-folders are the breed classes.

    Returns (class_root, class_names, candidates).  ``candidates`` lists every folder with
    >= 2 image-bearing sub-folders so layout surprises can be inspected.
    """
    extract_dir = Path(extract_dir)
    candidates = []
    for dirpath, dirnames, _ in os.walk(extract_dir):
        dirnames[:] = sorted(d for d in dirnames if not _is_hidden(d))
        kids = [d for d in dirnames if _has_images(Path(dirpath) / d)]
        if len(kids) >= 2:
            depth = len(Path(dirpath).relative_to(extract_dir).parts)
            candidates.append({"path": Path(dirpath), "n_classes": len(kids), "depth": depth, "classes": kids})
    if not candidates:
        raise DatasetLayoutError(
            "No folder with image sub-folders was found.\n" + directory_tree(extract_dir))
    exact = [c for c in candidates if expected and c["n_classes"] == expected]
    pool = exact or candidates
    best = sorted(pool, key=lambda c: (-c["n_classes"], c["depth"]))[0]
    return best["path"], sorted(best["classes"]), candidates


def verify_class_count(class_root: Path, class_names: list[str], expected: int, candidates=None) -> None:
    """Stop with a helpful diagnostic if the class count is not ``expected``."""
    if len(class_names) == expected:
        return
    msg = [f"Expected {expected} class folders but found {len(class_names)} under {class_root}.",
           "Detected directory tree:", directory_tree(class_root.parent if class_root.parent.exists() else class_root),
           f"Sample class folders: {class_names[:10]}"]
    if candidates:
        msg.append("Other candidate class roots: " + "; ".join(
            f"{c['path']} ({c['n_classes']})" for c in candidates[:8]))
    raise DatasetLayoutError("\n".join(msg))


def clean_class_name(name: str) -> str:
    """Display name: strip a leading WordNet id such as ``n02085620-`` and prettify."""
    name = re.sub(r"^n\d{8}[-_]", "", name)
    return name.replace("_", " ").replace("-", " ").strip().title()


# ----------------------------------------------------------------------------- scanning
def _inspect_file(path: Path, class_name: str, root: Path) -> dict:
    rec = {"path": path.relative_to(root).as_posix(), "class_name": class_name,
           "ext": path.suffix.lower(), "supported": path.suffix.lower() in IMAGE_EXTENSIONS,
           "readable": False, "error": "", "width": np.nan, "height": np.nan, "mode": "",
           "sha256": "", "bytes": 0}
    try:
        data = path.read_bytes()
        rec["bytes"] = len(data)
        rec["sha256"] = hashlib.sha256(data).hexdigest()
        if not rec["supported"]:
            rec["error"] = "unsupported_extension"
            return rec
        if not data:
            rec["error"] = "empty_file"
            return rec
        with Image.open(io.BytesIO(data)) as im:
            im.load()  # full decode catches truncated files
            rec.update(width=im.size[0], height=im.size[1], mode=im.mode, readable=True)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return rec


def scan_images(class_root: Path, class_names: Iterable[str], workers: int = 4) -> pd.DataFrame:
    """Inspect every file under each class folder (hash, size, decodability)."""
    class_root = Path(class_root)
    jobs = []
    for cls in class_names:
        for dirpath, dirnames, files in os.walk(class_root / cls):
            dirnames[:] = sorted(d for d in dirnames if not _is_hidden(d))
            for f in sorted(files):
                if f.startswith("."):
                    continue
                jobs.append((Path(dirpath) / f, cls))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda j: _inspect_file(j[0], j[1], class_root), jobs))
    return pd.DataFrame(rows).sort_values(["class_name", "path"]).reset_index(drop=True)


def imbalance_summary(counts: pd.Series) -> dict:
    return {
        "min": int(counts.min()), "max": int(counts.max()), "mean": float(counts.mean()),
        "median": float(counts.median()), "std": float(counts.std(ddof=0)),
        "max_over_min_ratio": float(counts.max() / max(counts.min(), 1)),
        "min_class": counts.idxmin(), "max_class": counts.idxmax(),
    }


def duplicate_report(scan: pd.DataFrame) -> dict:
    ok = scan[scan.readable]
    grp = ok.groupby("sha256")
    dup = grp.filter(lambda g: len(g) > 1)
    n_groups = dup["sha256"].nunique()
    cross = ok.groupby("sha256")["class_name"].nunique()
    conflicting = cross[cross > 1].index.tolist()
    return {
        "duplicate_groups": int(n_groups),
        "redundant_files": int(len(dup) - n_groups),
        "conflicting_label_groups": len(conflicting),
        "conflicting_hashes": conflicting[:20],
        "examples": dup.sort_values("sha256").head(20)[["path", "class_name", "sha256"]].to_dict("records"),
    }


def build_dataset_report(scan: pd.DataFrame, class_names: list[str]) -> dict:
    ok = scan[scan.readable]
    counts = ok.groupby("class_name").size().reindex(class_names, fill_value=0)
    return {
        "n_classes": len(class_names),
        "n_files_total": int(len(scan)),
        "n_images_readable": int(len(ok)),
        "unsupported_files": scan[~scan.supported][["path", "ext"]].to_dict("records")[:50],
        "n_unsupported": int((~scan.supported).sum()),
        "unreadable_or_corrupt": scan[scan.supported & ~scan.readable][["path", "error"]].to_dict("records")[:50],
        "n_unreadable": int((scan.supported & ~scan.readable).sum()),
        "width": ok.width.describe().round(1).to_dict() if len(ok) else {},
        "height": ok.height.describe().round(1).to_dict() if len(ok) else {},
        "imbalance": imbalance_summary(counts) if len(counts) else {},
        "duplicates": duplicate_report(scan) if len(ok) else {},
    }


# ------------------------------------------------------------------- manifest and splits
def assign_splits(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int,
                  group_duplicates: bool = True) -> tuple[pd.Series, list[str]]:
    """Reproducible per-class (stratified) split at group level.

    Groups = exact-duplicate files (same SHA-256, including across classes) when
    ``group_duplicates``; otherwise every file is its own group. A class with fewer than 3
    groups cannot appear in all three splits: it is placed entirely in *train* and reported.
    """
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index, dtype=object)
    notes: list[str] = []

    if group_duplicates:
        groups: dict[str, dict[str, list[int]]] = {}
        targets: dict[str, dict[str, int]] = {}
        assigned: dict[str, dict[str, int]] = {}
        split_names = ("train", "val", "test")

        for cls, g in df.sort_values("path").groupby("class_name", sort=True):
            hash_groups = g.groupby("sha256", sort=True).groups
            n = len(hash_groups)
            if n < 3:
                notes.append(f"class '{cls}' has only {n} unique image group(s): all placed in train; "
                             "it will be missing from validation/test.")
                targets[cls] = {"train": n, "val": 0, "test": 0}
            else:
                n_test = max(1, round(n * test_frac))
                n_val = max(1, round(n * val_frac))
                if n - n_test - n_val < 1:
                    n_test, n_val = 1, 1
                targets[cls] = {"train": n - n_test - n_val, "val": n_val, "test": n_test}
            assigned[cls] = {name: 0 for name in split_names}
            for digest, indices in hash_groups.items():
                groups.setdefault(digest, {})[cls] = list(indices)

        order = list(groups)
        rng.shuffle(order)
        order.sort(key=lambda digest: len(groups[digest]), reverse=True)
        for digest in order:
            classes = groups[digest]
            scores = {}
            for name in split_names:
                scores[name] = sum(
                    abs(targets[cls][name] - assigned[cls][name])
                    - abs(targets[cls][name] - assigned[cls][name] - 1)
                    for cls in classes
                )
            best_score = max(scores.values())
            choices = [name for name, score in scores.items() if score == best_score]
            chosen = str(rng.choice(choices))
            for cls, indices in classes.items():
                split.loc[indices] = chosen
                assigned[cls][chosen] += 1
        return split, notes

    for cls, g in df.sort_values("path").groupby("class_name", sort=True):
        groups = {k: list(idx) for k, idx in g.groupby("path").groups.items()}
        keys = sorted(groups, key=str)
        n = len(keys)
        if n < 3:
            notes.append(f"class '{cls}' has only {n} unique image group(s): all placed in train; "
                         "it will be missing from validation/test.")
            continue
        n_test = max(1, round(n * test_frac))
        n_val = max(1, round(n * val_frac))
        if n - n_test - n_val < 1:
            n_test, n_val = 1, 1
        order = rng.permutation(n)
        for rank, i in enumerate(order):
            name = "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
            split.loc[groups[keys[i]]] = name
    return split, notes


def build_manifest(scan: pd.DataFrame, class_names: list[str], val_frac: float, test_frac: float,
                   seed: int, group_duplicates: bool = True,
                   max_per_class: Optional[int] = None) -> tuple[pd.DataFrame, dict, list[str]]:
    """Return (manifest, class_to_idx, notes).  Only readable, supported images are kept."""
    ok = scan[scan.supported & scan.readable].copy()
    notes: list[str] = []
    if max_per_class:
        ok = ok.groupby("class_name", group_keys=False).head(max_per_class)
        notes.append(f"max_per_class={max_per_class}: dataset was deliberately truncated (quick run).")
    class_to_idx = {c: i for i, c in enumerate(sorted(class_names))}
    ok["label"] = ok["class_name"].map(class_to_idx).astype(int)
    ok["split"], split_notes = assign_splits(ok, val_frac, test_frac, seed, group_duplicates)
    notes += split_notes
    cols = ["path", "class_name", "label", "width", "height", "split", "sha256"]
    manifest = ok[cols].astype({"width": int, "height": int}).reset_index(drop=True)
    return manifest, class_to_idx, notes


def load_or_create_manifest(scan: pd.DataFrame, class_names: list[str], manifest_path: Path,
                            val_frac: float, test_frac: float, seed: int,
                            group_duplicates: bool = True, max_per_class: Optional[int] = None,
                            reuse: bool = True) -> tuple[pd.DataFrame, dict, list[str]]:
    """Reuse a saved split manifest if it still matches the files on disk, else create it."""
    manifest_path = Path(manifest_path)
    fresh, class_to_idx, notes = build_manifest(scan, class_names, val_frac, test_frac, seed,
                                                group_duplicates, max_per_class)
    if reuse and manifest_path.exists():
        saved = pd.read_csv(manifest_path)
        same_files = set(saved.path) == set(fresh.path) and \
            dict(zip(saved.path, saved.class_name)) == dict(zip(fresh.path, fresh.class_name))
        duplicates_together = not group_duplicates or \
            saved.groupby("sha256").split.nunique().le(1).all()
        if same_files and duplicates_together:
            notes.append(f"Reused saved split manifest {manifest_path.name} (exact same files).")
            return saved, class_to_idx, notes
        if same_files and not duplicates_together:
            notes.append("Saved manifest splits exact duplicates across splits; generating a new split.")
        backup = manifest_path.with_suffix(f".{int(time.time())}.bak.csv")
        shutil.copy2(manifest_path, backup)
        if not (same_files and not duplicates_together):
            notes.append(f"Saved manifest no longer matches the data; old copy kept as {backup.name}.")
        else:
            notes.append(f"Old manifest kept as {backup.name}.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(manifest_path, index=False)
    return fresh, class_to_idx, notes


def attach_abs_path(manifest: pd.DataFrame, class_root: Path) -> pd.DataFrame:
    out = manifest.copy()
    out["abs_path"] = [str(Path(class_root) / p) for p in out["path"]]
    return out


def split_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    return (manifest.groupby("split").agg(images=("path", "size"), classes=("label", "nunique"))
            .reindex(["train", "val", "test"]))
