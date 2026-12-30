"""Plotting helpers (matplotlib).  Every function can save to ``save`` and returns the figure."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

BLUE, ORANGE, GREY, RED, GREEN = "#2b6cb0", "#dd6b20", "#718096", "#c53030", "#2f855a"


def _finish(fig, save: Optional[Path]):
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=130, bbox_inches="tight")
    return fig


def plot_class_distribution(counts: pd.Series, save=None):
    counts = counts.sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(counts) * 0.11 + 1)),
                             gridspec_kw={"width_ratios": [3, 1]})
    axes[0].barh(counts.index, counts.values, color=BLUE)
    axes[0].set_xlabel("images"), axes[0].set_title("Images per breed (sorted)")
    axes[0].tick_params(axis="y", labelsize=5 if len(counts) > 60 else 8)
    axes[1].hist(counts.values, bins=min(20, max(counts.nunique(), 3)), color=ORANGE)
    axes[1].axvline(counts.mean(), color="k", ls="--", label=f"mean {counts.mean():.0f}")
    axes[1].set_title("Distribution of class sizes"), axes[1].set_xlabel("images per class"), axes[1].legend()
    return _finish(fig, save)


def show_samples(manifest: pd.DataFrame, class_names: Sequence[str], per_class: int = 1,
                 max_classes: int = 30, cols: int = 6, seed: int = 0, save=None, title="Sample images"):
    rng = np.random.default_rng(seed)
    chosen = list(class_names)[:max_classes]
    tiles = []
    for c in chosen:
        sub = manifest[manifest.class_name == c]
        for p in sub.sample(min(per_class, len(sub)), random_state=int(rng.integers(1e6))).abs_path:
            tiles.append((c, p))
    rows = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (c, p) in zip(axes.ravel(), tiles):
        ax.imshow(Image.open(p).convert("RGB")), ax.set_title(c[:22], fontsize=7)
    fig.suptitle(title)
    return _finish(fig, save)


def plot_dimensions(df: pd.DataFrame, save=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(df.width, df.height, s=4, alpha=0.3, color=BLUE)
    ax[0].set_xlabel("width px"), ax[0].set_ylabel("height px"), ax[0].set_title("Image dimensions")
    ax[1].hist((df.width / df.height).clip(0, 3), bins=40, color=ORANGE)
    ax[1].set_title("Aspect ratio (w/h)"), ax[1].set_xlabel("w/h")
    return _finish(fig, save)


def plot_split_distribution(manifest: pd.DataFrame, save=None):
    t = manifest.groupby(["split"]).size().reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(t.index, t.values, color=[BLUE, ORANGE, GREEN])
    for i, v in enumerate(t.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("Images per split")
    return _finish(fig, save)


def show_batch(images: np.ndarray, titles: Sequence[str], cols: int = 4, save=None, title=""):
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, im, t in zip(axes.ravel(), images, titles):
        ax.imshow(np.clip(im, 0, 255).astype("uint8")), ax.set_title(t, fontsize=8)
    if title:
        fig.suptitle(title)
    return _finish(fig, save)


def plot_history(hist: pd.DataFrame, title: str, save=None):
    x = hist["global_epoch"] if "global_epoch" in hist else np.arange(1, len(hist) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(x, hist["loss"], label="train", color=BLUE), ax[0].plot(x, hist["val_loss"], label="val", color=ORANGE)
    ax[1].plot(x, hist["accuracy"], label="train", color=BLUE), ax[1].plot(x, hist["val_accuracy"], label="val", color=ORANGE)
    if "phase" in hist and hist["phase"].nunique() > 1:
        boundary = x[(hist["phase"] != hist["phase"].iloc[0]).values].iloc[0] - 0.5
        for a in ax:
            a.axvline(boundary, color=GREY, ls="--", label="fine-tune starts")
    ax[0].set_title("Loss"), ax[1].set_title("Accuracy")
    for a in ax:
        a.set_xlabel("epoch"), a.legend()
    fig.suptitle(title)
    return _finish(fig, save)


def plot_confusion_full(cm: np.ndarray, save=None, normalize: bool = True):
    m = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(m, cmap="viridis", interpolation="nearest")
    ax.set_xlabel("predicted class index"), ax.set_ylabel("true class index")
    ax.set_title("Full confusion matrix (row-normalised)" if normalize else "Full confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _finish(fig, save)


def plot_confusion_zoom(cm: np.ndarray, class_names: Sequence[str], n_classes: int = 20, save=None):
    """Readable view: the ``n_classes`` breeds with the most off-diagonal errors."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pick = np.argsort(-(off.sum(0) + off.sum(1)))[:n_classes]
    pick = np.sort(pick)
    sub = cm[np.ix_(pick, pick)]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(sub, cmap="Blues")
    ax.set_xticks(range(len(pick))), ax.set_yticks(range(len(pick)))
    ax.set_xticklabels([class_names[i][:18] for i in pick], rotation=90, fontsize=7)
    ax.set_yticklabels([class_names[i][:18] for i in pick], fontsize=7)
    for i in range(len(pick)):
        for j in range(len(pick)):
            if sub[i, j]:
                ax.text(j, i, sub[i, j], ha="center", va="center", fontsize=6,
                        color="white" if sub[i, j] > sub.max() / 2 else "black")
    ax.set_xlabel("predicted"), ax.set_ylabel("true"), ax.set_title(f"Most-confused {len(pick)} breeds (counts)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _finish(fig, save)


def plot_per_class_f1(report: pd.DataFrame, n: int = 15, save=None):
    r = report.drop(index=[i for i in ("accuracy", "macro avg", "weighted avg") if i in report.index])
    r = r.sort_values("f1-score")
    sel = pd.concat([r.head(n), r.tail(n)])
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(sel) + 1))
    ax.barh(sel.index, sel["f1-score"], color=[RED] * min(n, len(r)) + [GREEN] * (len(sel) - min(n, len(r))))
    ax.set_xlabel("F1"), ax.set_title(f"Hardest {n} and easiest {n} breeds (test F1)")
    ax.tick_params(axis="y", labelsize=7)
    return _finish(fig, save)


def plot_confidence(pred: pd.DataFrame, save=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(pred[pred.correct].confidence, bins=bins, alpha=0.7, label="correct", color=GREEN)
    ax.hist(pred[~pred.correct].confidence, bins=bins, alpha=0.7, label="wrong", color=RED)
    ax.set_xlabel("top-1 confidence"), ax.set_ylabel("images"), ax.legend(), ax.set_title("Confidence distribution (test)")
    return _finish(fig, save)


def plot_reliability(bins: pd.DataFrame, ece: float, save=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.plot(bins.confidence, bins.accuracy, "o-", color=BLUE, label="model")
    ax.set_xlabel("mean confidence"), ax.set_ylabel("accuracy"), ax.set_title(f"Reliability diagram (ECE={ece:.3f})")
    ax.legend()
    return _finish(fig, save)


def prediction_gallery(pred: pd.DataFrame, root: Path, correct: bool, n: int = 8, cols: int = 4,
                       sort_by_confidence: bool = True, save=None):
    sub = pred[pred.correct == correct]
    sub = sub.sort_values("confidence", ascending=not correct) if sort_by_confidence else sub
    sub = sub.head(n)
    rows = max(1, int(np.ceil(len(sub) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), sub.iterrows()):
        ax.imshow(Image.open(Path(root) / r.path).convert("RGB"))
        ax.set_title(f"true: {r.class_name[:16]}\npred: {r.pred_breed[:16]} ({r.confidence:.0%})", fontsize=7,
                     color=GREEN if correct else RED)
    fig.suptitle("Confident CORRECT predictions" if correct else "High-confidence MISTAKES")
    return _finish(fig, save)


def plot_gradcam_panel(rows: list[dict], save=None):
    """rows: [{'img','heat','overlay','title'}]"""
    fig, axes = plt.subplots(len(rows), 3, figsize=(8, 2.8 * len(rows)), squeeze=False)
    for ax_row, r in zip(axes, rows):
        for ax, key, t in zip(ax_row, ("img", "heat", "overlay"), ("original", "Grad-CAM", "overlay")):
            ax.imshow(r[key]), ax.axis("off"), ax.set_title(t, fontsize=8)
        ax_row[0].set_ylabel(r["title"])
        ax_row[1].set_title(r["title"], fontsize=7)
    return _finish(fig, save)
