"""Generate notebooks/Dog_Breed_Classification_120_Advanced.ipynb.

Keeping the notebook as a generated file makes the explanations reviewable in one place and
guarantees the structural rule "every code cell is preceded by a Markdown explanation".
Run:  python tools/build_notebook.py
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "Dog_Breed_Classification_120_Advanced.ipynb"

cells: list = []
toc: list[tuple[int, str]] = []


def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def heading(level: int, title: str, body: str = ""):
    toc.append((level, title))
    md(f"{'#' * level} {title}\n\n{body}")


def step(title, purpose, variables, output, why, errors, code):
    """One teaching unit: a Markdown explanation followed by one code cell."""
    toc.append((3, title))
    md(f"### {title}\n\n"
       f"**Purpose.** {purpose}\n\n"
       f"**Key variables / functions.** {variables}\n\n"
       f"**Expected output.** {output}\n\n"
       f"**Why it matters.** {why}\n\n"
       f"**Common errors.** {errors}")
    cells.append(nbf.v4.new_code_cell(code.strip("\n")))


# =====================================================================================
# Title, brief, table of contents (TOC is inserted at index 1 at the end)
# =====================================================================================
md("""
# Dog Breed Classification (120 breeds) - Advanced Capstone
**DataMites project PRAICP-1007-120** &nbsp;|&nbsp; CNN baseline + EfficientNetB0 transfer learning + full evaluation, Grad-CAM and inference

> **Reading guide.** Every code cell is preceded by a Markdown cell that explains its *purpose*, *key variables*,
> *expected output*, *why it matters* and *common errors*. Run the notebook top-to-bottom.
""")

md("""
## 0. What the brief asks for vs. what this notebook adds

**Requirements taken from the DataMites brief (PM-PR-0019) - nothing else is assumed:**

| Item | Brief says |
|---|---|
| Business case | Develop a machine-learning model that can classify the breed of a dog |
| Project goal | Create a model that can classify the dog breed on the basis of an image |
| Feature detail | 120 directories with 120 breeds of dogs |
| Dataset | `https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/dog-breed-120.zip` |

The brief does **not** specify an architecture, accuracy target, deployment platform or train/validation/test split.

**Engineering enhancements introduced by this notebook (our choices, not requirements):** safe download/extraction,
data-quality checks, hash-based duplicate handling, reproducible stratified splits, a baseline CNN, EfficientNetB0
transfer learning with staged fine-tuning, validation-based model selection, a single held-out test evaluation,
calibration analysis, Grad-CAM, a reusable inference API, and model export.

**Honesty rules followed throughout:** no metric in this notebook is typed in by hand - every number is computed from
real predictions; the test set is touched exactly once, after model selection; and a *smoke-test* run (tiny synthetic
data, used only to prove the code works) is always labelled as such and its numbers carry no meaning.
""")


# =====================================================================================
heading(2, "1. Setup and configuration",
        "Locate the project, import the reusable modules in `src/`, fix random seeds and record the hardware/software.")

step("1.1 Imports, project root and environment",
     "Make the notebook runnable locally, in VS Code or in Google Colab; import the project modules; record the environment.",
     "`PROJECT_ROOT` (folder containing `src/`), `U.environment_info()` (Python/TensorFlow versions, CPU count, GPUs).",
     "A table listing Python, TensorFlow, Keras, NumPy versions and the GPU list (empty list = CPU only).",
     "Reproducibility starts with knowing exactly what the code ran on; the same record is saved with every trained model.",
     "`FileNotFoundError: Could not find the project root` - open the notebook from inside the project folder (or on Colab "
     "clone/upload the whole folder to `/content/dog-breed-120`). `ModuleNotFoundError` - run `pip install -r requirements.txt`.",
     '''
import os, sys, json, time, warnings
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules

def _find_project_root() -> Path:
    for cand in [Path.cwd(), *Path.cwd().parents, Path("/content/dog-breed-120")]:
        if (cand / "src" / "config.py").exists():
            return cand
    raise FileNotFoundError("Could not find the project root (folder with src/config.py). "
                            "Open the notebook inside the project folder, or upload the project to /content/dog-breed-120 on Colab.")

PROJECT_ROOT = _find_project_root()
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow's very chatty INFO logs
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from IPython.display import display
from src import config as C, data as D, pipeline as P, models as M, train as T
from src import evaluate as E, gradcam as G, inference as I, export as X, viz as V, utils as U

pd.set_option("display.max_columns", 50, "display.width", 160, "display.max_colwidth", 80)
ENV = U.environment_info()
print("Project root:", PROJECT_ROOT)
display(pd.Series(ENV, name="environment").to_frame())
''')

step("1.2 Configuration and random seed",
     "Create the single `Config` object that drives every later cell, and seed all random number generators.",
     "`cfg` (a `Config` dataclass: image size, batch size, epochs, learning rates, split fractions, thresholds...), "
     "`SMOKE` (True only when the environment variable `DOG120_SMOKE=1` is set - the tiny code-verification profile). "
     "Edit the *USER SETTINGS* block to override defaults; `None` means 'keep the default'.",
     "A printed JSON of the configuration. In a real run `smoke` is `False` and `expected_classes` is 120.",
     "One place for every hyper-parameter prevents silent inconsistencies between training, evaluation and inference, and the "
     "fixed seed (42) makes splits and weight initialisation repeatable.",
     "If you see `smoke: true` in a real run, unset the `DOG120_SMOKE` environment variable and restart the kernel.",
     '''
# ---------------- USER SETTINGS (None = keep default) ----------------
MANUAL_ZIP_PATH = None      # e.g. "/content/drive/MyDrive/dog-breed-120.zip" if the download fails
FORCE_DOWNLOAD  = None      # True = download again even if the ZIP exists
FORCE_REEXTRACT = None      # True = extract again even if a valid extraction exists
IMG_SIZE        = None      # default 224; try 288 or 320 only if you have the GPU memory
BATCH_SIZE      = None      # default 32
BACKBONE        = None      # "EfficientNetB0" (default) or "MobileNetV2"
FORCE_RETRAIN   = None      # True = ignore finished runs saved under artifacts/models
# ---------------------------------------------------------------------
overrides = {k: v for k, v in dict(manual_zip_path=MANUAL_ZIP_PATH, force_download=FORCE_DOWNLOAD,
             force_extract=FORCE_REEXTRACT, img_size=IMG_SIZE, batch_size=BATCH_SIZE,
             backbone=BACKBONE, force_retrain=FORCE_RETRAIN).items() if v is not None}
cfg = C.make_config(PROJECT_ROOT, **overrides)
cfg.make_dirs()
SMOKE = cfg.smoke
U.set_global_seed(cfg.seed, cfg.deterministic)
if SMOKE:
    print("*" * 78, "\\n SMOKE-TEST PROFILE: tiny synthetic data, no ImageNet weights, few epochs.",
          "\\n It only proves the code runs. Its numbers are NOT model results.\\n", "*" * 78, sep="")
print(json.dumps(cfg.to_dict(), indent=2, default=str))
''')


# =====================================================================================
heading(2, "2. Dataset download and extraction",
        "The ZIP is downloaded only if missing, extracted safely (no path traversal) and never modified afterwards.")

step("2.1 Download the dataset ZIP (or use a manual ZIP)",
     "Obtain `dog-breed-120.zip`. Download only if the file does not already exist; show progress and size; fall back to a manually supplied ZIP.",
     "`DATASET_URL` (the exact URL from the brief), `ZIP_PATH` (where the ZIP lives), `cfg.manual_zip_path` (offline fallback).",
     "Either 'ZIP already present ... skipping download', or progress lines and the final size. If the network is blocked you get a "
     "`DatasetDownloadError` with manual-download instructions.",
     "Re-downloading hundreds of MB on every run wastes time; a manual fallback keeps the project usable behind firewalls, on "
     "classroom networks or when the host is blocked.",
     "`DatasetDownloadError` / HTTP 403 / timeout - download the file in your browser from `DATASET_URL`, then set `MANUAL_ZIP_PATH` "
     "in cell 1.2 and re-run from there. A truncated download raises 'not a valid ZIP': delete the `.part`/ZIP file and retry.",
     '''
DATASET_URL = "https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/dog-breed-120.zip"   # from the DataMites brief
assert DATASET_URL == cfg.dataset_url, "Config URL differs from the URL in the brief"

ZIP_PATH = D.acquire_zip(DATASET_URL, cfg.zip_path, manual_zip=cfg.manual_zip_path, force=cfg.force_download)
print("ZIP in use:", ZIP_PATH, "-", D.format_bytes(ZIP_PATH.stat().st_size))
''')

step("2.2 Safe extraction, layout discovery and class-count check",
     "Extract the ZIP (blocking `../` path traversal and symlinks), find the folder that really contains the breed folders, and "
     "verify that it holds exactly 120 classes.",
     "`CLASS_ROOT` (folder whose sub-folders are breeds), `CLASS_NAMES` (sorted breed folder names), `LAYOUT_CANDIDATES` "
     "(every folder that looks like a class root - useful when the ZIP has extra wrapper folders).",
     "A directory tree, the detected class root and 'OK: 120 class folders'. If the count is not 120 the cell **stops** and prints the tree, "
     "sample folder names and other candidate roots.",
     "Hard-coding `data/dogs/train/...` breaks as soon as a ZIP has a different wrapper folder. Verifying the class count early catches "
     "wrong/partial downloads before hours of training are wasted.",
     "`DatasetLayoutError: Expected 120 ...` - read the printed tree: the ZIP may contain separate train/test folders or a partial "
     "archive. Re-download, or point `cfg.extract_dir` at the right data. Set `FORCE_REEXTRACT=True` after replacing the ZIP.",
     '''
D.safe_extract(ZIP_PATH, cfg.extract_dir, force=cfg.force_extract)
CLASS_ROOT, CLASS_NAMES, LAYOUT_CANDIDATES = D.discover_class_root(cfg.extract_dir, expected=cfg.expected_classes)
print(D.directory_tree(CLASS_ROOT, max_depth=2, max_entries=6))
D.verify_class_count(CLASS_ROOT, CLASS_NAMES, cfg.expected_classes, LAYOUT_CANDIDATES)
print(f"\\nOK: {len(CLASS_NAMES)} class folders under {CLASS_ROOT}")
print("First 5 classes:", CLASS_NAMES[:5])
''')


# =====================================================================================
heading(2, "3. Data validation",
        "Check every file: extension, decodability, size, hash. Nothing is deleted - problems are reported and excluded from the manifest.")

step("3.1 Scan every file (readability, dimensions, SHA-256) and check TensorFlow can decode it",
     "Open and fully decode each file with Pillow, record width/height/mode and a SHA-256 hash, then confirm TensorFlow can decode the same file.",
     "`scan` - one row per file: `path, class_name, ext, supported, readable, error, width, height, sha256, bytes`. "
     "`bad_tf` - files Pillow reads but TensorFlow cannot (e.g. CMYK JPEG).",
     "A progress-free but complete table `scan` and a line such as 'N files scanned; M TensorFlow-undecodable'. Takes about a minute for ~20k images.",
     "Corrupt or exotic files would otherwise crash `tf.data` in the middle of epoch 7. Hashes enable duplicate detection; "
     "the dimension statistics motivate the 224 px resize.",
     "A `PermissionError`/`OSError` means the extraction is incomplete - re-extract with `FORCE_REEXTRACT=True`. Very slow on network drives: copy the data to local disk.",
     '''
t0 = time.time()
scan = D.scan_images(CLASS_ROOT, CLASS_NAMES, workers=4)
ok_mask = scan.supported & scan.readable
bad_tf = P.find_tf_undecodable([str(CLASS_ROOT / p) for p in scan.loc[ok_mask, "path"]])
if bad_tf:
    bad_paths = {Path(p).relative_to(CLASS_ROOT).as_posix() for p, _ in bad_tf}
    hit = scan.path.isin(bad_paths)
    scan.loc[hit, ["readable", "error"]] = [False, "tensorflow_decode_failed"]
print(f"{len(scan)} files scanned in {time.time()-t0:.0f}s; {len(bad_tf)} TensorFlow-undecodable (excluded).")
display(scan.head())
''')

step("3.2 Data-quality report: unsupported/corrupt files, dimensions, class balance, duplicates",
     "Summarise everything that could hurt training and save it to `reports/dataset_report.json`.",
     "`report` (dict). `imbalance` = min/max/mean images per class and max/min ratio; `duplicates` = groups of byte-identical files.",
     "Counts of unsupported and unreadable files, width/height statistics, class-size statistics and the duplicate groups.",
     "Accuracy on 120 classes depends on clean, balanced data. **Duplicate policy:** exact duplicates are *kept* (we never silently delete data) "
     "but forced into the *same* split in section 4 so a copy of a training image can never appear in the test set. Near-duplicates (resized/re-encoded copies) "
     "cannot be found by hashes - they remain a possible source of optimistic scores and are listed under limitations.",
     "`KeyError: 'imbalance'` happens if no readable image was found - go back to 2.2 and inspect the tree. "
     "A non-zero `conflicting_label_groups` means the same file appears under two breeds: inspect and decide manually.",
     '''
report = D.build_dataset_report(scan, CLASS_NAMES)
U.save_json(report, cfg.reports_dir / "dataset_report.json")

display(pd.Series({
    "classes": report["n_classes"], "files_total": report["n_files_total"],
    "images_readable": report["n_images_readable"], "unsupported_files": report["n_unsupported"],
    "unreadable_or_corrupt": report["n_unreadable"],
    "duplicate_groups": report["duplicates"]["duplicate_groups"],
    "redundant_duplicate_files": report["duplicates"]["redundant_files"],
    "conflicting_label_groups": report["duplicates"]["conflicting_label_groups"]}, name="dataset checks").to_frame())
if report["n_unsupported"]:
    print("Unsupported files (first 10):"); display(pd.DataFrame(report["unsupported_files"]).head(10))
if report["n_unreadable"]:
    print("Unreadable/corrupt files (first 10):"); display(pd.DataFrame(report["unreadable_or_corrupt"]).head(10))
print("Class balance:"); display(pd.Series(report["imbalance"]).to_frame("value"))
print("Width/height statistics:"); display(pd.DataFrame({"width": report["width"], "height": report["height"]}))
if report["duplicates"]["duplicate_groups"]:
    print("Duplicate examples:"); display(pd.DataFrame(report["duplicates"]["examples"]).head(10))
''')


# =====================================================================================
heading(2, "4. Manifest and reproducible splits",
        "One CSV row per usable image with its label and split. The split is saved so every future run reproduces it exactly.")

step("4.1 Build the manifest, integer labels and stratified train/val/test split",
     "Create `dataset_manifest.csv` (path, class name, integer label, width, height, split, hash) with a stratified 70/15/15 split per breed.",
     "`manifest` (DataFrame, adds `abs_path` for loading), `CLASS_TO_IDX` / `IDX_TO_CLASS` (label mapping from sorted folder names - the dataset "
     "has no separate mapping file), `NUM_CLASSES`, `split_notes` (explicit notes for tiny classes or reused manifests).",
     "A split table (images and classes per split), `OK` assertions, and `artifacts/splits/dataset_manifest.csv` + `artifacts/class_mapping.json` on disk.",
     "The test set must stay untouched until the very end. Splitting *per class* guarantees all 120 breeds appear in every split; grouping exact duplicates prevents "
     "leakage; saving the manifest means a second run (or a colleague) gets the identical split. Fit-on-train-only preprocessing: our only data-derived "
     "quantity (class weights, 5.3) uses the training labels only.",
     "'class X has only 2 unique images' - the class goes entirely to *train* and is missing from val/test (stated in `split_notes`). If you changed the data and the "
     "old manifest no longer matches, a backup `*.bak.csv` is kept and a new split is generated.",
     '''
manifest, CLASS_TO_IDX, split_notes = D.load_or_create_manifest(
    scan, CLASS_NAMES, cfg.manifest_path, cfg.val_frac, cfg.test_frac, cfg.seed,
    group_duplicates=cfg.group_duplicates, max_per_class=cfg.max_per_class)
manifest = D.attach_abs_path(manifest, CLASS_ROOT)
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
NUM_CLASSES = len(CLASS_TO_IDX)
U.save_json({"class_to_idx": CLASS_TO_IDX, "idx_to_class": IDX_TO_CLASS,
             "label_source": "sub-directory names, sorted alphabetically"}, cfg.artifacts_dir / "class_mapping.json")

display(D.split_summary(manifest))
for n in split_notes: print("NOTE:", n)

paths = {s: set(manifest.path[manifest.split == s]) for s in ("train", "val", "test")}
assert not (paths["train"] & paths["val"] or paths["train"] & paths["test"] or paths["val"] & paths["test"]), "split overlap!"
assert manifest.groupby("sha256").split.nunique().max() == 1, "duplicate file crosses splits!"
assert NUM_CLASSES == cfg.expected_classes
print("OK: no path overlap between splits; exact duplicates stay together; classes =", NUM_CLASSES)
manifest.head()
''')


# =====================================================================================
heading(2, "5. Visual EDA and the input pipeline",
        "Look at the data, then build a fast `tf.data` pipeline with train-only augmentation.")

step("5.1 Class distribution and representative images",
     "Plot images per breed and show example photos; save pages of samples for all breeds under `reports/figures/`.",
     "`counts` (images per breed), `V.plot_class_distribution`, `V.show_samples`, `V.plot_dimensions`.",
     "A sorted bar chart plus histogram of class sizes, a grid of 30 breeds (one random photo each), and a scatter of image sizes / aspect ratios.",
     "EDA reveals imbalance, tiny images, unusual aspect ratios and labelling surprises *before* modelling. Note: EDA here is descriptive "
     "(no parameters are fitted), so looking at all splits does not leak information into training.",
     "Blank/black tiles mean a path problem - confirm `manifest.abs_path` exists. On Colab `Image.open` can be slow on Drive; copy data locally.",
     '''
counts = manifest.groupby("class_name").size()
V.plot_class_distribution(counts, save=cfg.reports_dir / "figures" / "class_distribution.png"); plt.show()

V.show_samples(manifest, CLASS_NAMES, per_class=1, max_classes=30, save=cfg.reports_dir / "figures" / "samples_page1.png",
               title="One random photo per breed (first 30 breeds)"); plt.show()
for page, start in enumerate(range(30, len(CLASS_NAMES), 30), start=2):      # remaining pages: saved, not displayed
    V.show_samples(manifest, CLASS_NAMES[start:], per_class=1, max_classes=30,
                   save=cfg.reports_dir / "figures" / f"samples_page{page}.png"); plt.close("all")
V.plot_dimensions(manifest, save=cfg.reports_dir / "figures" / "image_dimensions.png"); plt.show()
print(f"Images per breed: min={counts.min()}, median={counts.median():.0f}, max={counts.max()}")
''')

step("5.2 Preview the training augmentation",
     "Show original images next to randomly augmented versions so you can check that breed-identifying features survive.",
     "`aug` - Keras layers: horizontal flip, rotation (+/-4%*2pi ~ 14 degrees), zoom (+/-10%), contrast (+/-10%).",
     "A grid: each row an original and two augmented variants of the same photo.",
     "Augmentation fights over-fitting, but too much destroys the cues that define a breed (ear shape, coat colour and pattern, muzzle length). "
     "We therefore avoid vertical flips and strong colour jitter, and apply augmentation to **training data only** - never to validation or test.",
     "`ValueError` about shapes: the preview resizes images to `cfg.img_size` first - keep that line. If augmented images look washed out, "
     "lower `cfg.augmentation_strength`.",
     '''
aug = P.build_augmentation(cfg.augmentation_strength, cfg.seed)
demo = manifest[manifest.split == "train"].sample(4, random_state=cfg.seed)
imgs, titles = [], []
for p, name in zip(demo.abs_path, demo.class_name):
    raw = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    orig = tf.image.resize(raw, (cfg.img_size, cfg.img_size)).numpy()
    imgs.append(orig); titles.append(f"{name[:20]} (original)")
    for _ in range(2):
        imgs.append(aug(orig[None], training=True)[0].numpy()); titles.append("augmented")
V.show_batch(imgs, titles, cols=3, save=cfg.reports_dir / "figures" / "augmentation_preview.png", title="Training-time augmentation"); plt.show()
''')

step("5.3 Build the tf.data pipelines and class weights",
     "Create fast, batched, prefetched datasets for **train** and **validation** (the test set is deliberately *not* built yet) and decide about class weights.",
     "`train_ds` (shuffled, augmented), `val_ds` (ordered, no augmentation), `class_weight` (dict or `None`), `cw_info` (imbalance ratio and the decision). "
     "Pixels are float32 in [0, 255]; each model rescales internally.",
     "A batch shape like `(32, 224, 224, 3)` float32 with int32 labels, the cache decision and the class-weight decision.",
     "Parallel decoding + caching + prefetching keeps the accelerator busy. Images are decoded to RGB, resized to a fixed square and cached as uint8 "
     "(4x smaller than float32). Class weights are computed from **training labels only** and used only if max/min class size exceeds "
     f"`cfg.class_weight_ratio_threshold` (a documented heuristic, 1.5).",
     "`ResourceExhaustedError` / RAM exhaustion with caching: set `cfg.cache = 'none'` or lower `cfg.cache_limit_gb`. "
     "Slow first epoch is normal - the cache is filled then.",
     '''
datasets = P.make_splits_datasets(manifest, cfg, splits=("train", "val"))
train_ds, val_ds = datasets["train"], datasets["val"]
train_df = manifest[manifest.split == "train"].reset_index(drop=True)
val_df   = manifest[manifest.split == "val"].reset_index(drop=True)

class_weight, cw_info = P.compute_class_weights(train_df.label.values, NUM_CLASSES, cfg.class_weight_ratio_threshold)
print("class weights:", cw_info)
xb, yb = next(iter(train_ds))
print("train batch:", xb.shape, xb.dtype, "| labels:", yb.shape, yb.dtype, "| pixel range:", float(tf.reduce_min(xb)), "-", float(tf.reduce_max(xb)))
print("cached:", P.should_cache(len(train_df), cfg.img_size, cfg.cache_limit_gb, cfg.cache),
      "| train images:", len(train_df), "| val images:", len(val_df))
''')


# =====================================================================================
heading(2, "6. Baseline CNN (from scratch)",
        "A deliberately small convolutional network is the reference point: any benefit of transfer learning must be measured against it.")

step("6.1 Train the baseline CNN",
     "Train a 4-block Conv-BN-ReLU-MaxPool network with global average pooling, dropout and a 120-way softmax from random initialisation.",
     "`baseline_model`, `baseline_hist` (per-epoch loss/accuracy/top-5), `baseline_info` (training time, parameters, size, environment). "
     "Callbacks: early stopping on `val_accuracy`, best-checkpoint saving, learning-rate reduction on plateau. Mixed precision is enabled only if a GPU exists.",
     "Epoch logs, then a table of the run's information. If a finished run is found in `artifacts/models/baseline_cnn/` it is loaded instead of retrained ('[resume]').",
     "Without a baseline you cannot tell whether the sophisticated model actually helped. Mixed float16 speeds up GPUs but can underflow gradients (Keras applies loss "
     "scaling) so the softmax layer is kept in float32 for numerical stability.",
     "Accuracy stuck near 1/120 = 0.8% means a label/pipeline bug (check 5.3 output). Out-of-memory: lower `BATCH_SIZE`. To retrain, set `FORCE_RETRAIN=True`.",
     '''
USING_MIXED_PRECISION = M.maybe_enable_mixed_precision(cfg.mixed_precision)
print("mixed precision:", USING_MIXED_PRECISION)
baseline_model, baseline_hist, baseline_info = T.train_baseline(cfg, train_ds, val_ds, NUM_CLASSES, class_weight)
display(pd.Series({k: v for k, v in baseline_info.items() if k != "environment"}).to_frame("baseline"))
''')

step("6.2 Baseline learning curves",
     "Plot training vs validation loss and accuracy per epoch.",
     "`V.plot_history(baseline_hist, ...)` saved to `reports/figures/history_baseline.png`.",
     "Two panels. Training curves rising while validation flattens/declines indicates over-fitting.",
     "Learning curves are the first diagnostic for under/over-fitting and for deciding whether more data, regularisation or a better model is required.",
     "`KeyError: 'val_loss'` - the model was trained without validation data; re-run 6.1.",
     '''
V.plot_history(baseline_hist, "Baseline CNN", save=cfg.reports_dir / "figures" / "history_baseline.png"); plt.show()
''')


# =====================================================================================
heading(2, "7. Transfer learning with EfficientNetB0",
        "Reuse ImageNet features: train a new head first, then carefully fine-tune the top of the backbone.")

step("7.1 Train the transfer model (frozen head, then fine-tune)",
     "Phase 1 trains only the new head (GAP -> BatchNorm -> Dropout -> 120-way softmax) on a frozen EfficientNetB0. Phase 2 unfreezes the last "
     "`cfg.finetune_layers` backbone layers with a 100x lower learning rate, **keeping BatchNorm layers frozen**.",
     "`transfer_model`, `transfer_hist` (column `phase` = head/finetune), `transfer_info`. The better phase by validation accuracy is kept.",
     "Epoch logs for both phases, a message with the number of unfrozen weight tensors, and an info table including training time, total/trainable "
     "parameters and saved model size.",
     "A randomly initialised head on top of pretrained features produces large, noisy gradients; training it first protects the backbone. "
     "Fine-tuning adapts high-level features to dog-breed details; a tiny learning rate avoids destroying them, and frozen BatchNorm keeps ImageNet statistics "
     "stable when batches are small.",
     "`RuntimeError: Could not load ImageNet weights` - no internet to Keras' weight host; fix the network or (knowingly) set `cfg.weights=None`. "
     "Validation accuracy dropping at fine-tune start is normal for 1-2 epochs.",
     '''
TRANSFER_NAME = f"transfer_{cfg.backbone.lower()}"
transfer_model, transfer_hist, transfer_info = T.train_transfer(cfg, train_ds, val_ds, NUM_CLASSES, class_weight, name=TRANSFER_NAME)
display(pd.Series({k: v for k, v in transfer_info.items() if k not in ("environment",)}).to_frame(TRANSFER_NAME))
''')

step("7.2 Transfer-learning curves",
     "Plot loss/accuracy across both phases; a dashed line marks where fine-tuning starts.",
     "`V.plot_history(transfer_hist, ...)`.",
     "Two panels with a vertical divider between head training and fine-tuning.",
     "Shows whether fine-tuning helped (validation curves should improve after the divider) or merely over-fit.",
     "No divider appears when fine-tuning was skipped (`finetune_epochs=0`) - that is expected.",
     '''
V.plot_history(transfer_hist, f"{cfg.backbone} transfer learning", save=cfg.reports_dir / "figures" / "history_transfer.png"); plt.show()
''')


# =====================================================================================
heading(2, "8. Optional hyper-parameter experiments",
        "A compact, resource-aware comparison. Skipped by default on real data because it multiplies training time.")

step("8.1 Run (or skip) extra configurations",
     "Train additional transfer-learning variants - a stronger-dropout/lower-LR head and a MobileNetV2 backbone - and log their **validation** metrics to CSV/JSON.",
     "`RUN_EXPERIMENTS` (set to True to run), `EXPERIMENTS` (list of override dicts), `candidates` (all trained models, name -> (model, info)), "
     "`experiment_table`.",
     "If skipped: 'NOT RUN' (nothing is saved or claimed). If run: a table of validation accuracy per configuration plus `reports/experiments.csv/json`.",
     "Hyper-parameter choices should be justified by validation evidence. The test set is **never** used here. One run per configuration (single seed) means small differences "
     "are not statistically meaningful - do not over-interpret them.",
     "Long runtime - run on a GPU. `KeyError` in overrides: only `backbone, dropout, head_lr, finetune_lr, finetune_layers, head_epochs, finetune_epochs, weights` are accepted.",
     '''
RUN_EXPERIMENTS = os.environ.get("DOG120_SMOKE") == "1"      # set True to run the experiments on real data
EXPERIMENTS = [
    {"name": "exp_dropout0.5_headlr5e-4", "dropout": 0.5, "head_lr": 5e-4},
    {"name": "exp_mobilenetv2",           "backbone": "MobileNetV2"},
]

candidates = {"baseline_cnn": (baseline_model, baseline_info), TRANSFER_NAME: (transfer_model, transfer_info)}
experiment_table = pd.DataFrame()
if RUN_EXPERIMENTS:
    rows = []
    for ex in EXPERIMENTS:
        kw = {k: v for k, v in ex.items() if k != "name"}
        m, h, info = T.train_transfer(cfg, train_ds, val_ds, NUM_CLASSES, class_weight, name=ex["name"], **kw)
        candidates[ex["name"]] = (m, info)
        rows.append({"experiment": ex["name"], **{f"cfg_{k}": v for k, v in kw.items()},
                     "best_val_accuracy": info["best_val_accuracy"], "training_seconds": info["training_seconds"],
                     "params": info["total_params"]})
    experiment_table = pd.DataFrame(rows)
    experiment_table.to_csv(cfg.reports_dir / "experiments.csv", index=False)
    U.save_json(rows, cfg.reports_dir / "experiments.json")
    display(experiment_table)
else:
    print("NOT RUN: experiments are optional. Set RUN_EXPERIMENTS = True to run them (no experiment results exist or are claimed).")
''')


# =====================================================================================
heading(2, "9. Model comparison and selection (validation only)",
        "The model is chosen on validation data. The test set has not been used so far.")

step("9.1 Compare candidates on the validation set and select the best",
     "Predict on validation data for every trained candidate, compute metrics from those predictions and pick the winner by validation top-1 accuracy (ties: lower log-loss).",
     "`val_table` (one row per model: top-1, top-5, macro/weighted F1, log-loss, parameters, size, training time), `BEST_NAME`, `best_model`.",
     "A sorted comparison table (labelled **validation**) and the name of the selected model; saved to `reports/model_comparison_validation.csv`.",
     "Selecting on the test set would make the reported test score optimistic (selection bias). We also avoid claiming one model is 'superior' unless the validation gap is "
     "large relative to run-to-run noise - these are single-seed runs.",
     "`RuntimeError: Got N predictions for M images` - the dataset order was changed; rebuild `val_ds` with 5.3.",
     '''
val_rows = []
for name, (m, info) in candidates.items():
    pv = E.predict_probs(m, val_ds, len(val_df))
    met = E.compute_metrics(val_df.label.values, pv, [IDX_TO_CLASS[i] for i in range(NUM_CLASSES)])["summary"]
    val_rows.append({"model": name, "split": "VALIDATION", **{k: met[k] for k in ("top1_accuracy", "top5_accuracy", "macro_f1", "weighted_f1", "log_loss")},
                     "params": info["total_params"], "size_mb": info.get("model_size_mb"), "train_seconds": info["training_seconds"]})
val_table = pd.DataFrame(val_rows).sort_values(["top1_accuracy", "log_loss"], ascending=[False, True]).reset_index(drop=True)
val_table.to_csv(cfg.reports_dir / "model_comparison_validation.csv", index=False)
display(val_table)

BEST_NAME = val_table.loc[0, "model"]
best_model, best_info = candidates[BEST_NAME]
VAL_METRICS = val_table.loc[0].to_dict()
print(f"Selected by VALIDATION top-1 accuracy: {BEST_NAME}")
''')


# =====================================================================================
heading(2, "10. Final evaluation on the held-out test set (once)",
        "The test split is built and scored here for the first time. No further tuning is allowed after this point.")

step("10.1 Predict on the test set",
     "Build the test dataset (no shuffling, no augmentation) and collect softmax probabilities from the selected model.",
     "`test_df`, `test_ds`, `test_probs` (N x 120 probabilities), `y_test`, `CLASS_LIST` (names ordered by label). `TEST_EVALUATED` blocks accidental second evaluation.",
     "'Test images: N' and the shape of `test_probs`. Probabilities are also saved to `artifacts/test_probabilities.npy`.",
     "One-shot evaluation gives an unbiased estimate of performance on unseen photos. Guarding with a flag documents the intent and stops you from "
     "repeatedly peeking at the test set while 'improving' the model.",
     "`AssertionError: test set already evaluated` - restart the kernel and run again if you really intend to re-evaluate (and then report that honestly).",
     '''
assert "TEST_EVALUATED" not in globals(), "test set already evaluated in this session - do not tune on it"
CLASS_LIST = [IDX_TO_CLASS[i] for i in range(NUM_CLASSES)]
test_df = manifest[manifest.split == "test"].reset_index(drop=True)
test_ds = P.make_dataset(test_df.abs_path, test_df.label, cfg.img_size, cfg.batch_size, training=False, cache=False)
test_probs = E.predict_probs(best_model, test_ds, len(test_df))
y_test = test_df.label.values
TEST_EVALUATED = True
np.save(cfg.artifacts_dir / "test_probabilities.npy", test_probs)
print("Test images:", len(test_df), "| probabilities:", test_probs.shape, "| selected model:", BEST_NAME)
''')

step("10.2 Test metrics and per-class report",
     "Compute top-1/top-5 accuracy, macro and weighted precision/recall/F1 and the per-breed classification report from the saved predictions.",
     "`test_res['summary']` (overall metrics), `test_res['report']` (per-class precision/recall/F1/support).",
     "A one-column table labelled **TEST** and the 10 weakest breeds by F1; files `reports/test_metrics.json` and `reports/per_class_report.csv`.",
     "Accuracy alone is insufficient for a 120-class task: the classes are not perfectly balanced, so a high accuracy can hide weak small classes; "
     "**macro** metrics weight every breed equally, **weighted** metrics follow class frequency, and **top-5** accuracy shows whether the right breed is at least "
     "among the candidates (useful for visually similar breeds).",
     "Very low macro-F1 with decent accuracy signals a few classes the model never predicts - inspect the per-class report.",
     '''
test_res = E.compute_metrics(y_test, test_probs, CLASS_LIST)
TEST_METRICS = {"split": "TEST", "model": BEST_NAME, **test_res["summary"]}
U.save_json(TEST_METRICS, cfg.reports_dir / "test_metrics.json")
test_res["report"].to_csv(cfg.reports_dir / "per_class_report.csv")
display(pd.Series(TEST_METRICS).to_frame("TEST (held-out)"))
rep = test_res["report"].drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
print("Weakest breeds by F1:"); display(rep.sort_values("f1-score").head(10))
''')

step("10.3 Confusion matrix and most frequent confusions",
     "Compute the full 120x120 confusion matrix, save it, draw the full heat-map and a readable zoom on the most-confused breeds, and list the top breed pairs that get mixed up.",
     "`cm` (rows = true, columns = predicted), `conf_table` (top confusions with counts and share of the true class).",
     "Two figures, a table such as 'breed A -> predicted as breed B (count)', and `reports/confusion_matrix.csv`, `reports/top_confusions.csv`.",
     "The matrix shows *which* breeds are confused, which accuracy cannot. Frequent confusions between visually similar breeds are understandable; confusions between very different "
     "breeds hint at label noise, background shortcuts or data problems.",
     "A 120x120 matrix is unreadable with labels - that is why we also plot the zoom on the most-confused breeds.",
     '''
cm = E.confusion(y_test, test_probs, NUM_CLASSES)
pd.DataFrame(cm, index=CLASS_LIST, columns=CLASS_LIST).to_csv(cfg.reports_dir / "confusion_matrix.csv")
conf_table = E.top_confusions(cm, CLASS_LIST, n=15)
conf_table.to_csv(cfg.reports_dir / "top_confusions.csv", index=False)
V.plot_confusion_full(cm, save=cfg.reports_dir / "figures" / "confusion_full.png"); plt.show()
V.plot_confusion_zoom(cm, CLASS_LIST, n_classes=20, save=cfg.reports_dir / "figures" / "confusion_zoom.png"); plt.show()
V.plot_per_class_f1(test_res["report"], n=10, save=cfg.reports_dir / "figures" / "per_class_f1.png"); plt.show()
display(conf_table)
''')

step("10.4 Confidence distribution, calibration and high-confidence mistakes",
     "Study how confident the model is when right vs wrong, compute the Expected Calibration Error (ECE), draw a reliability diagram and list the most confident wrong predictions.",
     "`pred` (one row per test image with prediction and confidence), `ece`, `bins`, `confident_errors`.",
     "A confidence histogram (correct vs wrong), a reliability diagram with ECE, a table of high-confidence mistakes, and `reports/test_predictions.csv`.",
     "A usable classifier must also know when it is unsure. ECE measures the average gap between stated confidence and actual accuracy (lower is better; 0 = perfectly calibrated). "
     "Fine-tuned networks are often over-confident, which is why the inference API adds uncertainty warnings.",
     "An empty `confident_errors` table simply means no wrong prediction had confidence above 0.5.",
     '''
pred = E.prediction_table(test_df, test_probs, CLASS_LIST)
pred.to_csv(cfg.reports_dir / "test_predictions.csv", index=False)
ece, bins = E.expected_calibration_error(y_test, test_probs, n_bins=15)
TEST_METRICS["ece"] = ece; U.save_json(TEST_METRICS, cfg.reports_dir / "test_metrics.json")
bins.to_csv(cfg.reports_dir / "calibration_bins.csv", index=False)
V.plot_confidence(pred, save=cfg.reports_dir / "figures" / "confidence_hist.png"); plt.show()
V.plot_reliability(bins, ece, save=cfg.reports_dir / "figures" / "reliability.png"); plt.show()
print(f"Mean confidence when correct: {pred[pred.correct].confidence.mean():.3f} | when wrong: {pred[~pred.correct].confidence.mean() if (~pred.correct).any() else float('nan'):.3f} | ECE: {ece:.4f}")
confident_errors = pred[~pred.correct].sort_values("confidence", ascending=False).head(10)
display(confident_errors[["path", "class_name", "pred_breed", "confidence"]])
''')

step("10.5 Gallery of correct and incorrect predictions",
     "Show test photos the model gets right with high confidence and the photos it gets wrong with the highest confidence.",
     "`V.prediction_gallery(pred, CLASS_ROOT, correct=True/False)`.",
     "Two image grids with true vs predicted breed and confidence in the title (green = correct, red = wrong).",
     "Looking at actual failures reveals causes numbers cannot: look-alike breeds, multiple dogs, tiny dogs in the frame, puppies, or mislabelled photos.",
     "`FileNotFoundError` - `CLASS_ROOT` changed after splitting; re-run 2.2.",
     '''
V.prediction_gallery(pred, CLASS_ROOT, correct=True,  n=8, save=cfg.reports_dir / "figures" / "gallery_correct.png"); plt.show()
V.prediction_gallery(pred, CLASS_ROOT, correct=False, n=8, save=cfg.reports_dir / "figures" / "gallery_errors.png"); plt.show()
''')


# =====================================================================================
heading(2, "11. Explainability with Grad-CAM",
        "Visualise which image regions most increased the predicted breed's score.")

step("11.1 Grad-CAM on selected test images",
     "Validate the target convolutional layer for the chosen architecture, then draw original / heat-map / overlay for two correct and two incorrect test predictions.",
     "`target_layer` (`G.find_last_conv_layer`: `top_activation` for EfficientNetB0, `out_relu` for MobileNetV2, `pool4` for the baseline), "
     "`G.gradcam_heatmap`, `G.overlay_heatmap`.",
     "A printed layer name with its output shape and a 3-column panel per image.",
     "Grad-CAM weights the last convolutional feature map by the gradient of the class score. **What it means:** regions that influenced this score. "
     "**What it does not mean:** it is not proof of human-like reasoning, not a guarantee the prediction is right, and background shortcuts (grass, leash, "
     "sofa) can light up too. It is a debugging aid, not an explanation certificate.",
     "`ValueError: ... not a top-level layer` - nested sub-models are unsupported; our models are built as flat graphs so this works for both backbones. "
     "Use `layer_name=` to try another layer.",
     '''
target_layer = G.find_last_conv_layer(best_model)
print("Grad-CAM target layer:", target_layer, "| output shape:", best_model.get_layer(target_layer).output.shape)

uniq = pred.drop_duplicates("sha256")          # avoid showing byte-identical duplicate files twice
picks = pd.concat([uniq[uniq.correct].sort_values("confidence", ascending=False).head(2),
                   uniq[~uniq.correct].sort_values("confidence", ascending=False).head(2)])
rows = []
for _, r in picks.iterrows():
    raw = tf.io.decode_image(tf.io.read_file(str(CLASS_ROOT / r.path)), channels=3, expand_animations=False)
    img = tf.image.resize(raw, (cfg.img_size, cfg.img_size)).numpy()
    cam, cls, prob = G.gradcam_heatmap(best_model, img, layer_name=target_layer)
    heat, overlay = G.overlay_heatmap(img, cam)
    rows.append({"img": np.clip(img, 0, 255).astype("uint8"), "heat": heat, "overlay": overlay,
                 "title": f"true: {r.class_name[:18]} | pred: {CLASS_LIST[cls][:18]} ({prob:.0%})"})
V.plot_gradcam_panel(rows, save=cfg.reports_dir / "figures" / "gradcam.png"); plt.show()
''')


# =====================================================================================
heading(2, "12. Export, inference and batch prediction",
        "Package the selected model for reuse and test the inference API.")

step("12.1 Save the deployment artifacts",
     "Write the selected Keras model, class mapping JSON, model metadata JSON and training-config JSON to `artifacts/deployment/`, then reload the model and run a smoke test.",
     "`MODEL_DIR`, `X.save_deployment_artifacts`, `X.smoke_test_saved_model` (probabilities must sum to 1 and lie in [0,1]).",
     "A list of saved files and `{'ok': True, ...}` from the smoke test.",
     "A model is only useful if it can be reloaded together with the *exact* label mapping and input size it was trained with. "
     "Metadata records validation and test metrics, parameters, size, training time and hardware. Model binaries are git-ignored.",
     "`ValueError: ... does not match the class mapping` - the saved model and mapping come from different runs; re-run this cell.",
     '''
MODEL_DIR = cfg.artifacts_dir / "deployment"
X.save_deployment_artifacts(best_model, MODEL_DIR, CLASS_TO_IDX, cfg, best_info, VAL_METRICS, TEST_METRICS)
print(sorted(p.name for p in MODEL_DIR.iterdir()))
sample = xb[:1].numpy()
print("reload smoke test:", X.smoke_test_saved_model(MODEL_DIR, sample))
''')

step("12.2 Top-k inference on held-out examples and a user image",
     "Load the saved model through `DogBreedPredictor`, predict top-1/top-5 breeds with probabilities and uncertainty warnings for three test images, an optional image of your own, and a deliberately corrupt file.",
     "`predictor.predict(path_or_bytes, k=5)` returns `status`, `top_k` (breed, probability), `warnings`. `USER_IMAGE_PATH` - set it to try your own photo.",
     "For each image: true breed, top-5 table, and warnings. The corrupt file produces a friendly `error` rather than a crash.",
     "Inference code must validate input (type, readable, minimum size) and communicate uncertainty. The warnings use two documented heuristics: confidence "
     "< 50% and a top-2 margin < 15%. They are **not guarantees**. Softmax confidence is also **not** a reliable out-of-distribution detector - a cat photo can still get 'confident' breed scores.",
     "`FileNotFoundError: Missing model.keras` - run 12.1 first. `Unsupported file type` - use JPG/PNG/BMP/GIF.",
     '''
predictor = I.DogBreedPredictor(MODEL_DIR, cfg.confidence_threshold, cfg.margin_threshold)
USER_IMAGE_PATH = None        # e.g. "/path/to/my_dog.jpg"

def show_prediction(path, truth=None):
    r = predictor.predict(path, k=cfg.top_k)
    print("=" * 70, "\\n", Path(path).name, "| true breed:", truth or "unknown", "| status:", r["status"])
    if r["status"] != "ok":
        print("ERROR (handled gracefully):", r["error"]); return
    display(pd.DataFrame(r["top_k"])[["breed", "probability"]].style.format({"probability": "{:.1%}"}))
    for w in r["warnings"]: print(" !", w)

for _, row in test_df.sample(3, random_state=cfg.seed).iterrows():
    show_prediction(CLASS_ROOT / row.path, row.class_name)
if USER_IMAGE_PATH:
    show_prediction(USER_IMAGE_PATH)
bad_file = cfg.artifacts_dir / "not_an_image.jpg"; bad_file.write_bytes(b"corrupt bytes")
show_prediction(bad_file, "n/a (corrupt file)")
''')

step("12.3 Batch prediction to CSV",
     "Predict many images at once and export the top-k breeds and probabilities to `reports/batch_predictions.csv`.",
     "`predictor.predict_batch(paths, k, csv_path)` -> DataFrame with `status`, `top1_breed`, `top1_prob`, ... `low_confidence`.",
     "A table of up to 20 test images plus the CSV on disk. Unreadable inputs get `status='error'` instead of stopping the batch.",
     "Real use means folders of photos, not single files; a robust batch API lets one bad file fail alone.",
     "Memory/time grows linearly with the list; for thousands of images use `tf.data` (see section 5) rather than this convenience loop.",
     '''
batch_df = predictor.predict_batch([CLASS_ROOT / p for p in test_df.path.head(20)], k=cfg.top_k, csv_path=cfg.reports_dir / "batch_predictions.csv")
display(batch_df.head(10))
print("saved:", cfg.reports_dir / "batch_predictions.csv", "| errors:", int((batch_df.status != "ok").sum()))
''')

step("12.4 Optional: TensorFlow Lite export and verification",
     "Convert the model to TFLite (smaller, mobile-friendly), run it on one image and compare its probabilities with Keras.",
     "`X.export_tflite` returns a dict: `status`, size, `max_abs_diff_vs_keras`, `same_top1`, `verified`.",
     "`status: ok` with a small numeric difference, or `status: failed` with the reason - failure here does not affect the rest of the project.",
     "Edge deployment needs a compact runtime format; verifying numerically prevents shipping a silently different model. ONNX export is intentionally not included "
     "(extra dependencies, less reliable conversion for this stack).",
     "Conversion errors are common with new Keras/TensorFlow combinations - upgrade TensorFlow or skip this optional step.",
     '''
tflite_result = X.export_tflite(best_model, MODEL_DIR / "model.tflite", sample)
U.save_json(tflite_result, cfg.reports_dir / "tflite_export.json")
print(tflite_result)
''')


# =====================================================================================
heading(2, "13. What we built and what to report",
        "A student-friendly summary and an automatically generated evaluation report.")

step("13.1 Generate the evaluation report from saved results",
     "Assemble `reports/evaluation_report.md` from the JSON/CSV files written above, so every number in the report comes from a real run.",
     "`TEST_METRICS`, `val_table`, `conf_table`, `report` (data checks), `cfg.smoke`.",
     "The Markdown report text printed below and saved to `reports/evaluation_report.md`.",
     "Hand-typed results drift from reality. Generating the report from artifacts keeps the write-up honest and repeatable.",
     "If the report says 'SMOKE TEST' the numbers come from synthetic data and must not be reported as model performance.",
     '''
def _fmt(df): return df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)
try:
    import tabulate  # noqa: F401
except ImportError:
    _fmt = lambda df: "```\\n" + df.to_string(index=False) + "\\n```"

banner = ("> **SMOKE TEST - synthetic data used only to verify the code. These numbers are NOT model results.**\\n\\n" if SMOKE else "")
lines = [f"# Evaluation report - {BEST_NAME}", "", banner,
         f"* Classes: {NUM_CLASSES} | images readable: {report['n_images_readable']} | train/val/test: "
         f"{(manifest.split=='train').sum()}/{(manifest.split=='val').sum()}/{(manifest.split=='test').sum()}",
         f"* Duplicates: {report['duplicates']['duplicate_groups']} groups ({report['duplicates']['redundant_files']} redundant files), kept but never split apart",
         f"* Unsupported files: {report['n_unsupported']} | unreadable/corrupt: {report['n_unreadable']}",
         f"* Class-weights used: {cw_info['used']} (max/min ratio {cw_info['max_over_min_ratio']:.2f})", "",
         "## Validation comparison (used for model selection)", _fmt(val_table), "",
         "## Held-out TEST metrics (evaluated once)",
         _fmt(pd.Series({k: v for k, v in TEST_METRICS.items() if isinstance(v, (int, float))}).rename("value").reset_index().rename(columns={"index": "metric"})), "",
         "## Most frequent confusions (test)", _fmt(conf_table.head(10)) if len(conf_table) else "none", "",
         "## Caveats",
         "* Single training run per model (one seed): small differences are not statistically established.",
         "* Near-duplicate images (re-encoded/resized copies) cannot be detected by hashes and may inflate scores.",
         "* Softmax confidence is not a reliable out-of-distribution detector; the model only knows these breeds.",
         "* Grad-CAM is a visual aid, not proof of correct reasoning."]
text = "\\n".join(lines)
(cfg.reports_dir / "evaluation_report.md").write_text(text, encoding="utf-8")
print(text)
''')

md("""
### 13.2 End-to-end pipeline in plain language (for students)

1. **Get the data** - download the ZIP once, unpack it safely, and *discover* where the 120 breed folders are.
2. **Check the data** - every image is opened; broken files and exact copies are found. Nothing is deleted.
3. **Split fairly** - for every breed, most photos go to *train*, some to *validation*, some to *test*. Copies of the same photo stay together. The split is saved.
4. **Feed the network** - a `tf.data` pipeline reads, resizes and batches images in parallel. Only training images are randomly flipped/rotated/zoomed.
5. **Baseline** - a small CNN trained from scratch tells us what "no pre-training" achieves.
6. **Transfer learning** - EfficientNetB0 already knows general visual features from ImageNet. We train a new 120-way head, then gently fine-tune the top layers.
7. **Choose with validation** - the model with the best *validation* score wins. The test set stays sealed.
8. **Judge once on test** - accuracy, top-5, macro/weighted F1, confusion matrix, calibration.
9. **Look inside** - Grad-CAM heat-maps show where the network "looked" (a hint, not a proof).
10. **Use it** - the saved model, label map and metadata power `DogBreedPredictor` (single image, upload bytes, or a batch exported to CSV), with warnings when the model is unsure.

### 13.3 What to report

* The dataset facts **as observed in your run** (class count, images, duplicates, corrupt files) - from `reports/dataset_report.json`.
* Validation table (`reports/model_comparison_validation.csv`) and which model was selected **and why**.
* **Test** top-1, top-5, macro-F1, weighted-F1, ECE (`reports/test_metrics.json`) - labelled as test results.
* The most frequent confusions and 2-3 failure examples with a plausible explanation.
* Limitations: single seed, near-duplicate leakage risk, softmax over-confidence, only these 120 breeds, Grad-CAM is not proof.
* If you ran in smoke mode or skipped experiments, say so explicitly.

### 13.4 Troubleshooting quick reference

| Symptom | Fix |
|---|---|
| Download fails / 403 | Download manually, set `MANUAL_ZIP_PATH` (cell 1.2) |
| `Expected 120 class folders` | Read the printed tree; wrong/partial ZIP; `FORCE_REEXTRACT=True` after replacing it |
| Out of memory | Lower `BATCH_SIZE`, `cfg.cache='none'`, or use a smaller `IMG_SIZE` |
| ImageNet weights fail to load | Check internet; only then (knowingly) use `cfg.weights=None` |
| Want to retrain | `FORCE_RETRAIN=True` |
""")

# =====================================================================================
# Table of contents
def _anchor(t: str) -> str:
    return re.sub(r"\s+", "-", t.strip())

toc_lines = ["## Table of contents", ""]
for level, title in toc:
    if level == 2:
        toc_lines.append(f"* [{title}](#{_anchor(title)})")
    else:
        toc_lines.append(f"    * [{title}](#{_anchor(title)})")
toc_lines.append("    * [13.2 End-to-end pipeline in plain language](#13.2-End-to-end-pipeline-in-plain-language-(for-students))")
cells.insert(2, nbf.v4.new_markdown_cell("\n".join(toc_lines)))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.validate(nb)
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} with {sum(c.cell_type == 'code' for c in cells)} code cells and {sum(c.cell_type == 'markdown' for c in cells)} markdown cells")
