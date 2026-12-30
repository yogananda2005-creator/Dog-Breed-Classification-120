"""Metrics computed from real predictions: top-k, precision/recall/F1, confusion, calibration."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, precision_recall_fscore_support)


def predict_probs(model, ds, expected_n: int) -> np.ndarray:
    probs = model.predict(ds, verbose=0)
    if len(probs) != expected_n:
        raise RuntimeError(f"Got {len(probs)} predictions for {expected_n} images - dataset order broken.")
    return probs


def topk_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 5) -> float:
    k = min(k, probs.shape[1])
    topk = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    return float((topk == y_true[:, None]).any(axis=1).mean())


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: Sequence[str]) -> dict:
    """Overall metrics + per-class report, all derived from ``probs``."""
    y_true = np.asarray(y_true)
    n_cls = len(class_names)
    y_pred = probs.argmax(1)
    labels = np.arange(n_cls)
    out = {"n_samples": int(len(y_true)), "top1_accuracy": float((y_pred == y_true).mean()),
           "top5_accuracy": topk_accuracy(y_true, probs, 5)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out.update({f"{avg}_precision": float(p), f"{avg}_recall": float(r), f"{avg}_f1": float(f)})
    out["log_loss"] = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1)).mean())
    rep = classification_report(y_true, y_pred, labels=labels, target_names=list(class_names),
                                output_dict=True, zero_division=0)
    report_df = pd.DataFrame(rep).T
    return {"summary": out, "report": report_df}


def confusion(y_true, probs, n_cls: int) -> np.ndarray:
    return confusion_matrix(y_true, probs.argmax(1), labels=np.arange(n_cls))


def top_confusions(cm: np.ndarray, class_names: Sequence[str], n: int = 15) -> pd.DataFrame:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-off, axis=None)[:n], off.shape))[0]
    rows = [{"true_breed": class_names[i], "predicted_as": class_names[j], "count": int(off[i, j]),
             "share_of_true_class": float(off[i, j] / max(cm[i].sum(), 1))}
            for i, j in idx if off[i, j] > 0]
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, probs, n_bins: int = 15) -> tuple[float, pd.DataFrame]:
    """ECE: weighted mean |accuracy - confidence| over equal-width confidence bins."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            rows.append({"bin_low": lo, "bin_high": hi, "count": int(m.sum()),
                         "accuracy": float(correct[m].mean()), "confidence": float(conf[m].mean())})
    return float(ece), pd.DataFrame(rows)


def prediction_table(df_split: pd.DataFrame, probs: np.ndarray, class_names: Sequence[str]) -> pd.DataFrame:
    top1 = probs.argmax(1)
    t = df_split[["path", "class_name", "label", "sha256"]].reset_index(drop=True).copy()
    t["pred_label"] = top1
    t["pred_breed"] = [class_names[i] for i in top1]
    t["confidence"] = probs.max(1)
    t["correct"] = t.pred_label == t.label
    return t
