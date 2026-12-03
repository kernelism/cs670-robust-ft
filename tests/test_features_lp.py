import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from rft.features import extract_split_features, load_features
from rft.linear_probe import fit_linear_probe, head_logits
from rft.models import build_classifier, load_head, save_head


def _blobs(n=300, d=10, k=4, seed=0, shift=3.0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, shift, (k, d))
    y = rng.integers(0, k, n)
    X = centers[y] + rng.normal(0, 1, (n, d)) + 5.0  # offset so standardisation matters
    return X.astype(np.float32), y


def test_extracted_features_are_cached_and_match_backbone(contract, tmp_path):
    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4, pretrained=False).eval()
    extract_split_features(m, contract, "id_val", tmp_path, torch.device("cpu"), batch_size=8, num_workers=0)
    X, idx, y = load_features(tmp_path, "id_val")
    assert X.shape == (16, m.feat_dim) and X.dtype == np.float32
    meta = pd.read_parquet(contract / "metadata.parquet")
    assert sorted(idx) == sorted(meta[meta.split == "id_val"].idx)
    mtime = (tmp_path / "id_val.npy").stat().st_mtime_ns
    extract_split_features(m, contract, "id_val", tmp_path, torch.device("cpu"), batch_size=8, num_workers=0)
    assert (tmp_path / "id_val.npy").stat().st_mtime_ns == mtime  # cached, not recomputed


def test_lp_selects_C_on_validation_and_records_sweep():
    X, y = _blobs()
    Xv, yv = _blobs(seed=1)
    res = fit_linear_probe(X, y, Xv, yv, num_classes=4, Cs=[1e-4, 1e-2, 1.0])
    assert res["best_C"] in [1e-4, 1e-2, 1.0]
    accs = {r["C"]: r["val_acc"] for r in res["sweep"]}
    assert res["best_C"] == max(accs, key=accs.get)


def test_folded_head_reproduces_sklearn_predictions():
    X, y = _blobs()
    Xv, yv = _blobs(seed=1)
    res = fit_linear_probe(X, y, Xv, yv, num_classes=4, Cs=[0.1])
    sk, scaler = res["sklearn"], res["scaler"]
    W, b = res["weight"], res["bias"]
    assert np.array_equal(head_logits(Xv, W, b).argmax(1), sk.predict(scaler.transform(Xv)))
    assert np.allclose(head_logits(Xv, W, b), sk.decision_function(scaler.transform(Xv)), atol=1e-3)


def test_loaded_lp_head_in_classifier_matches_sklearn(tmp_path):
    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4, pretrained=False)
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 2, (4, m.feat_dim))
    y = rng.integers(0, 4, 200)
    X = (centers[y] + rng.normal(0, 1, (200, m.feat_dim))).astype(np.float32)
    res = fit_linear_probe(X, y, X, y, num_classes=4, Cs=[1.0])
    load_head(m, save_head(tmp_path / "h.pt", res["weight"], res["bias"], backbone="test_vit"))
    with torch.no_grad():
        logits = m.head(torch.from_numpy(X)).numpy()
    assert np.array_equal(logits.argmax(1), res["sklearn"].predict(res["scaler"].transform(X)))


def test_class_missing_from_train_gets_a_never_predicted_row():
    X, y = _blobs(k=4)
    keep = y != 2
    res = fit_linear_probe(X[keep], y[keep], X, y, num_classes=4, Cs=[1.0])
    W, b = res["weight"], res["bias"]
    assert W.shape == (4, X.shape[1])
    assert (head_logits(X, W, b).argmax(1) != 2).all()


def test_features_cli_subset_limits_each_split(contract, tmp_path):
    from rft.features import main as features_main

    features_main(["--backbone", "test_vit", "--data_dir", str(contract), "--out", str(tmp_path / "f"),
                   "--num_classes", "4", "--device", "cpu", "--num_workers", "0", "--subset", "8",
                   "--splits", "train", "test"])
    for s in ["train", "test"]:
        X, idx, y = load_features(tmp_path / "f", s)
        assert len(idx) == 8 and len(set(y)) == 4  # stratified


def test_features_subset_defaults_to_its_own_directory(contract, tmp_path, monkeypatch):
    from rft.features import main as features_main

    monkeypatch.chdir(tmp_path)
    features_main(["--backbone", "test_vit", "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu",
                   "--num_workers", "0", "--subset", "8", "--splits", "id_val"])
    assert (tmp_path / "features" / "test_vit_sub8" / "id_val.npy").exists()
    assert not (tmp_path / "features" / "test_vit").exists()  # the full-data cache path is never touched
