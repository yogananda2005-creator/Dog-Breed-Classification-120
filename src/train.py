"""Training routines (baseline, frozen-head + fine-tune transfer learning)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import tensorflow as tf

from .models import (build_baseline_cnn, build_transfer_model, compile_model, model_stats,
                     unfreeze_top_layers)
from .utils import environment_info, load_json, save_json

keras = tf.keras


def _callbacks(ckpt: Path, log_csv: Path, patience: int, lr_patience: int):
    return [
        keras.callbacks.EarlyStopping("val_accuracy", mode="max", patience=patience, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy", mode="max", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=lr_patience, min_lr=1e-7),
        keras.callbacks.CSVLogger(str(log_csv)),
    ]


def _fit(model, train_ds, val_ds, epochs, out_dir: Path, tag: str, cfg, class_weight):
    ckpt, log = out_dir / f"{tag}.keras", out_dir / f"{tag}_log.csv"
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight, shuffle=False,
                     callbacks=_callbacks(ckpt, log, cfg.patience, cfg.lr_patience), verbose=2)
    model.load_weights(ckpt)  # guarantee the best epoch's weights, whatever EarlyStopping did
    df = pd.DataFrame(hist.history)
    df.insert(0, "epoch", range(1, len(df) + 1))
    df.insert(1, "phase", tag)
    return df, ckpt


def _cached(out_dir: Path, force: bool):
    final, hist, info = out_dir / "best.keras", out_dir / "history.csv", out_dir / "info.json"
    if final.exists() and hist.exists() and info.exists() and not force:
        print(f"[resume] found finished run in {out_dir} - loading it (Config.force_retrain=True to redo).")
        return keras.models.load_model(final, compile=False), pd.read_csv(hist), load_json(info)
    return None


def train_baseline(cfg, train_ds, val_ds, num_classes: int, class_weight: Optional[dict] = None,
                   name: str = "baseline_cnn"):
    out = cfg.models_dir / name
    out.mkdir(parents=True, exist_ok=True)
    hit = _cached(out, cfg.force_retrain)
    if hit:
        return hit
    model = build_baseline_cnn(num_classes, cfg.img_size)
    compile_model(model, cfg.baseline_lr, num_classes)
    t0 = time.time()
    hist, ckpt = _fit(model, train_ds, val_ds, cfg.baseline_epochs, out, "baseline", cfg, class_weight)
    seconds = time.time() - t0
    model.save(out / "best.keras")
    hist.to_csv(out / "history.csv", index=False)
    info = {"name": name, "type": "baseline_cnn_from_scratch", "training_seconds": round(seconds, 1),
            "best_val_accuracy": float(hist.val_accuracy.max()), "epochs_run": len(hist),
            "environment": environment_info(), **model_stats(model, out / "best.keras")}
    save_json(info, out / "info.json")
    return model, hist, info


def train_transfer(cfg, train_ds, val_ds, num_classes: int, class_weight: Optional[dict] = None,
                   name: str = "transfer", **overrides):
    """Phase 1: train the new head on a frozen backbone.  Phase 2: fine-tune the top layers at a
    low learning rate (BatchNorm frozen).  The better phase (by validation accuracy) is kept."""
    p = {"backbone": cfg.backbone, "dropout": cfg.dropout, "head_lr": cfg.head_lr,
         "finetune_lr": cfg.finetune_lr, "finetune_layers": cfg.finetune_layers,
         "head_epochs": cfg.head_epochs, "finetune_epochs": cfg.finetune_epochs,
         "weights": cfg.weights, **overrides}
    out = cfg.models_dir / name
    out.mkdir(parents=True, exist_ok=True)
    hit = _cached(out, cfg.force_retrain)
    if hit:
        return hit
    model, base = build_transfer_model(num_classes, cfg.img_size, p["backbone"], p["weights"], p["dropout"])
    t0 = time.time()
    compile_model(model, p["head_lr"], num_classes)
    h1, ck1 = _fit(model, train_ds, val_ds, p["head_epochs"], out, "head", cfg, class_weight)
    best1 = float(h1.val_accuracy.max())
    h2, best2 = pd.DataFrame(), -1.0
    if p["finetune_epochs"] > 0 and p["finetune_layers"] > 0:
        n_unfrozen = unfreeze_top_layers(base, p["finetune_layers"])
        print(f"Fine-tuning: {n_unfrozen} backbone weight tensors trainable (BatchNorm kept frozen).")
        compile_model(model, p["finetune_lr"], num_classes)  # must recompile after changing trainable
        h2, ck2 = _fit(model, train_ds, val_ds, p["finetune_epochs"], out, "finetune", cfg, class_weight)
        best2 = float(h2.val_accuracy.max())
        if best2 < best1:  # fine-tuning did not help: go back to the head-only weights
            print(f"Fine-tuning did not improve val accuracy ({best2:.4f} < {best1:.4f}); keeping head-phase weights.")
            model.load_weights(ck1)
    seconds = time.time() - t0
    model.save(out / "best.keras")
    hist = pd.concat([h1, h2], ignore_index=True)
    hist["global_epoch"] = range(1, len(hist) + 1)
    hist.to_csv(out / "history.csv", index=False)
    info = {"name": name, "type": "transfer_learning", "params": p, "training_seconds": round(seconds, 1),
            "best_val_accuracy_head": best1, "best_val_accuracy_finetune": best2 if best2 >= 0 else None,
            "best_val_accuracy": max(best1, best2), "epochs_run": len(hist),
            "environment": environment_info(), **model_stats(model, out / "best.keras")}
    save_json(info, out / "info.json")
    return model, hist, info
