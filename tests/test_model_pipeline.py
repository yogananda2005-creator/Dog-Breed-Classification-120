import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from PIL import Image

from src import data, pipeline
from src.config import make_config
from src.evaluate import compute_metrics, expected_calibration_error, top_confusions, confusion
from src.export import save_deployment_artifacts, smoke_test_saved_model
from src.gradcam import find_last_conv_layer, gradcam_heatmap, overlay_heatmap
from src.inference import DogBreedPredictor
from src.models import (build_baseline_cnn, build_transfer_model, compile_model, unfreeze_top_layers)


def _ds(fx, split, training=False, size=64, aug=False):
    m = data.attach_abs_path(fx["manifest"], fx["root"])
    sub = m[m.split == split]
    a = pipeline.build_augmentation(1.0, 1) if aug else None
    return sub, pipeline.make_dataset(sub.abs_path, sub.label, size, 8, training, a, cache=False)


def test_preprocessing_shape_and_dtype(fixture_env):
    sub, ds = _ds(fixture_env, "val")
    x, y = next(iter(ds))
    assert x.shape[1:] == (64, 64, 3) and x.dtype == tf.float32 and y.dtype == tf.int32
    assert float(tf.reduce_max(x)) <= 255 and float(tf.reduce_min(x)) >= 0


def test_val_pipeline_is_deterministic_and_unaugmented(fixture_env):
    _, ds = _ds(fixture_env, "val")
    a = np.concatenate([x.numpy() for x, _ in ds])
    b = np.concatenate([x.numpy() for x, _ in ds])
    assert np.array_equal(a, b)


def test_train_augmentation_changes_pixels(fixture_env):
    _, plain = _ds(fixture_env, "train", training=False)
    _, aug = _ds(fixture_env, "train", training=True, aug=True)
    xp = next(iter(plain))[0].numpy()
    xa = next(iter(aug))[0].numpy()
    assert xp.shape == xa.shape and not np.array_equal(xp, xa)


def test_auto_cache_budget_covers_all_requested_splits(fixture_env, monkeypatch):
    cfg = make_config(fixture_env["tmp"], cache="auto", cache_limit_gb=0.0005)
    manifest = pd.DataFrame({
        "split": ["train"] * 5 + ["val"] * 2,
        "abs_path": [f"image_{i}.jpg" for i in range(7)],
        "label": [0] * 7,
    })
    cache_options = []

    def capture_cache(*args, cache=False, **kwargs):
        cache_options.append(cache)
        return object()

    monkeypatch.setattr(pipeline, "make_dataset", capture_cache)

    datasets = pipeline.make_splits_datasets(manifest, cfg)

    assert set(datasets) == {"train", "val"}
    assert cache_options == [False, False]


def test_class_weights_only_when_imbalanced():
    w, info = pipeline.compute_class_weights([0] * 10 + [1] * 10, 2, 1.5)
    assert w is None and not info["used"]
    w, info = pipeline.compute_class_weights([0] * 30 + [1] * 10, 2, 1.5)
    assert info["used"] and w[1] > w[0]


def test_undecodable_detection(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"junk")
    assert pipeline.find_tf_undecodable([str(bad)])[0][0] == str(bad)


def test_120_class_output_and_probabilities():
    for builder in (lambda: build_baseline_cnn(120, 64), lambda: build_transfer_model(120, 64, weights=None)[0]):
        m = builder()
        p = m.predict(np.random.rand(2, 64, 64, 3).astype("float32") * 255, verbose=0)
        assert p.shape == (2, 120)
        assert (p >= 0).all() and (p <= 1).all() and np.allclose(p.sum(1), 1, atol=1e-4)


def test_mobilenet_backbone_builds():
    m, base = build_transfer_model(10, 64, "MobileNetV2", weights=None)
    assert m.output_shape == (None, 10) and not base.trainable


def test_finetune_keeps_batchnorm_frozen():
    m, base = build_transfer_model(6, 64, weights=None)
    n = unfreeze_top_layers(base, 30)
    assert n > 0
    bns = [l for l in base.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    assert bns and not any(l.trainable for l in bns)
    assert any(l.trainable for l in base.layers[-30:])
    assert not any(l.trainable for l in base.layers[:-30])
    compile_model(m, 1e-5, 6)


def test_gradcam_layers_valid_for_both_architectures(fixture_env):
    img = np.random.rand(64, 64, 3).astype("float32") * 255
    for model, expected in ((build_transfer_model(6, 64, weights=None)[0], "top_activation"),
                            (build_baseline_cnn(6, 64), None)):
        name = find_last_conv_layer(model)
        if expected:
            assert name == expected
        cam, idx, prob = gradcam_heatmap(model, img)
        assert cam.ndim == 2 and 0 <= cam.min() and cam.max() <= 1 + 1e-6 and 0 <= prob <= 1
        heat, ov = overlay_heatmap(img, cam)
        assert heat.shape == ov.shape == (64, 64, 3)
    with pytest.raises(ValueError):
        gradcam_heatmap(model, img, layer_name="predictions")


def test_metrics_from_known_predictions():
    names = ["a", "b", "c"]
    y = np.array([0, 1, 2, 2])
    p = np.array([[.9, .05, .05], [.1, .8, .1], [.2, .3, .5], [.6, .3, .1]])
    r = compute_metrics(y, p, names)["summary"]
    assert r["top1_accuracy"] == 0.75 and r["top5_accuracy"] == 1.0
    cm = confusion(y, p, 3)
    assert cm.sum() == 4 and cm[2, 0] == 1
    assert top_confusions(cm, names).iloc[0].predicted_as == "a"
    ece, _ = expected_calibration_error(y, p)
    assert 0 <= ece <= 1


@pytest.fixture(scope="module")
def saved_dir(fixture_env, tmp_path_factory):
    cfg = make_config(fixture_env["tmp"], smoke=True, img_size=64)
    model = build_baseline_cnn(6, 64)
    out = tmp_path_factory.mktemp("export")
    save_deployment_artifacts(model, out, fixture_env["class_to_idx"], cfg, {"name": "t"}, {"val": 1})
    return out, model


def test_save_load_consistency_and_smoke(saved_dir):
    out, model = saved_dir
    x = np.random.rand(1, 64, 64, 3).astype("float32") * 255
    assert smoke_test_saved_model(out, x)["ok"]
    reloaded = tf.keras.models.load_model(out / "model.keras", compile=False)
    assert np.allclose(model.predict(x, verbose=0), reloaded.predict(x, verbose=0), atol=1e-5)


def test_inference_outputs_and_error_handling(saved_dir, fixture_env, tmp_path):
    out, _ = saved_dir
    pred = DogBreedPredictor(out)
    img = next(fixture_env["root"].rglob("img_001.jpg"))
    r = pred.predict(img, k=5)
    assert r["status"] == "ok" and len(r["top_k"]) == 5
    probs = r["probabilities"]
    assert probs.shape == (6,) and abs(probs.sum() - 1) < 1e-4 and probs.min() >= 0
    assert any("out-of-distribution" in w for w in r["warnings"])
    assert pred.predict(img.read_bytes())["status"] == "ok"           # raw bytes (uploads)
    corrupt = fixture_env["root"] / fixture_env["classes"][0] / "broken.jpg"
    assert pred.predict(corrupt)["status"] == "error"                  # corrupt file
    assert pred.predict(tmp_path / "missing.jpg")["status"] == "error"
    assert pred.predict(fixture_env["root"] / fixture_env["classes"][0] / "notes.txt")["status"] == "error"
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8)).save(tiny)
    assert "too small" in pred.predict(tiny)["error"]
    df = pred.predict_batch([img, corrupt], csv_path=tmp_path / "p.csv")
    assert list(df.status) == ["ok", "error"] and (tmp_path / "p.csv").exists()
