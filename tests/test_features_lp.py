import pytest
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


# ---- backbone_spec in feature extraction ----------------------------------------------------------
class _ShapeRecorder(torch.nn.Module):
    """Stands in for a backbone with a 256 px input (Satlas): records the input size it was fed."""

    def __init__(self):
        super().__init__()
        self.backbone_name = "fake256"
        self.seen = set()
        self.backbone = self._forward

    def _forward(self, x):
        self.seen.add(tuple(x.shape[1:]))
        return x.mean(dim=(2, 3))


def test_feature_extraction_uses_the_backbone_spec_input_size(contract, tmp_path, monkeypatch):
    import rft.evaluate as ev

    monkeypatch.setattr(ev, "backbone_spec", lambda name: dict(
        input_size=256, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), family="satlas", has_text_tower=False))
    m = _ShapeRecorder()
    extract_split_features(m, contract, "id_val", tmp_path, torch.device("cpu"), batch_size=8, num_workers=0)
    assert m.seen == {(3, 256, 256)}


# ---- L-BFGS linear probe (Parthav's definition) ---------------------------------------------------
from rft.linear_probe import LBFGS_WDS, _l2norm, fit_linear_probe_lbfgs  # noqa: E402


def test_lbfgs_wd_grid_is_parthavs():
    assert LBFGS_WDS == [0.0, 1e-7, 1e-6, 1e-5, 1e-4]


def test_lbfgs_lp_separates_a_separable_problem_and_picks_a_wd_on_val():
    X, y = _blobs(n=400, d=16, k=4, shift=6.0)
    Xv = X[:200] + np.random.default_rng(2).normal(0, 0.05, (200, 16)).astype(np.float32)
    yv = y[:200]
    res = fit_linear_probe_lbfgs(X, y, Xv, yv, num_classes=4)
    assert res["best_wd"] in LBFGS_WDS
    assert [r["wd"] for r in res["sweep"]] == LBFGS_WDS
    best = next(r for r in res["sweep"] if r["wd"] == res["best_wd"])
    assert best["val_acc"] >= 0.99 and best["train_acc"] >= 0.99
    # ties go to the first wd in grid order (Parthav: strictly better replaces)
    top = max(r["val_acc"] for r in res["sweep"])
    assert res["best_wd"] == next(r["wd"] for r in res["sweep"] if r["val_acc"] == top)
    logits = head_logits(_l2norm(Xv), res["weight"], res["bias"])
    assert (logits.argmax(1) == yv).mean() == best["val_acc"]


def test_lbfgs_lp_minimises_mean_ce_plus_wd_w_squared_with_unpenalised_bias():
    """Stationarity of loss = mean CE(l2norm(X) W^T + b) + wd * ||W||^2: the bias gradient is the CE
    gradient alone (bias unpenalised); the W gradient includes 2 * wd * W."""
    X, y = _blobs(n=300, d=8, k=3, shift=1.0)
    wd = 1e-2
    res = fit_linear_probe_lbfgs(X, y, X, y, num_classes=3, wds=[wd], max_iter=300)
    W = torch.tensor(res["weight"], requires_grad=True)
    b = torch.tensor(res["bias"], requires_grad=True)
    Z = torch.from_numpy(_l2norm(X))
    ce = torch.nn.functional.cross_entropy(Z @ W.T + b, torch.from_numpy(y).long())
    gW, gb = torch.autograd.grad(ce, (W, b))
    assert torch.allclose(gW + 2 * wd * W.detach(), torch.zeros_like(gW), atol=1e-4)
    assert torch.allclose(gb, torch.zeros_like(gb), atol=1e-4)
    assert float(W.detach().abs().max()) > 1e-3  # actually moved off the zero init


def test_lbfgs_head_logits_match_the_classifier_with_feat_norm(tmp_path):
    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4, pretrained=True).eval()
    x = torch.randn(32, 3, 224, 224)
    y = np.arange(32) % 4
    with torch.no_grad():
        F_ = m.backbone(x).numpy()
    res = fit_linear_probe_lbfgs(F_, y, F_, y, num_classes=4)
    load_head(m, save_head(tmp_path / "h.pt", res["weight"], res["bias"], backbone="test_vit", feat_norm=True))
    assert m.feat_norm is True
    with torch.no_grad():
        out = m(x).numpy()
    assert np.allclose(out, head_logits(_l2norm(F_), res["weight"], res["bias"]), atol=1e-4)


def _lp_cli(contract, tmp_path, *extra):
    from rft.features import main as features_main
    from rft.linear_probe import main as lp_main

    fdir = tmp_path / "f"
    if not (fdir / "test.npy").exists():
        features_main(["--backbone", "test_vit", "--data_dir", str(contract), "--out", str(fdir),
                       "--num_classes", "4", "--device", "cpu", "--num_workers", "0"])
    return lp_main(["--backbone", "test_vit", "--features_dir", str(fdir), "--out_dir", str(tmp_path / "o"),
                    "--num_classes", "4", *extra])


def test_lp_cli_lbfgs_writes_a_feat_norm_head_and_records_the_solver(contract, tmp_path):
    import json

    run_dir = _lp_cli(contract, tmp_path, "--solver", "lbfgs", "--device", "cpu")
    head = torch.load(run_dir / "head.pt", weights_only=False)
    assert head["feat_norm"] is True and head["extra"]["solver"] == "lbfgs"
    info = json.loads((run_dir / "run.json").read_text())
    assert info["solver"] == "lbfgs" and info["feat_norm"] is True and info["wd"] in LBFGS_WDS
    assert info["lbfgs_iters"] == 300 and info["C"] is None
    assert [r["wd"] for r in json.loads((run_dir / "lp_sweep.json").read_text())] == LBFGS_WDS
    for s in ("train", "id_val", "id_test", "val", "test"):
        assert (run_dir / f"preds_{s}.parquet").exists()


def test_lp_cli_reads_the_solver_from_a_config(contract, tmp_path):
    import json

    cfg = tmp_path / "c.yaml"
    cfg.write_text("backbone: test_vit\nlp_solver: lbfgs\n")
    run_dir = _lp_cli(contract, tmp_path, "--config", str(cfg), "--device", "cpu")
    assert json.loads((run_dir / "run.json").read_text())["solver"] == "lbfgs"


def test_lp_cli_default_solver_is_still_sklearn(contract, tmp_path):
    import json

    run_dir = _lp_cli(contract, tmp_path, "--Cs", "1.0", "--no_refine")
    info = json.loads((run_dir / "run.json").read_text())
    assert info["solver"] == "sklearn" and info["feat_norm"] is False and info["C"] == 1.0
    assert torch.load(run_dir / "head.pt", weights_only=False)["feat_norm"] is False


def _fake_features(fdir, n=40, d=8, k=4):
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 3, (k, d))
    for i, s in enumerate(("train", "id_val", "id_test", "val", "test")):
        y = np.arange(n) % k
        np.save(fdir / f"{s}.npy", (centers[y] + rng.normal(0, 1, (n, d))).astype(np.float32))
        np.save(fdir / f"{s}_idx.npy", np.arange(n, dtype=np.int64) + 1000 * i)
        np.save(fdir / f"{s}_y.npy", y.astype(np.int64))


NEW_KEYS = ("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m", "clip_vitl14",
            "skyclip_vitl14", "remoteclip_vitl14")


@pytest.mark.parametrize("key", NEW_KEYS)
def test_new_backbones_default_to_lbfgs_without_config_or_solver(tmp_path, key):
    import json

    from rft.linear_probe import main as lp_main

    (tmp_path / "f").mkdir()
    _fake_features(tmp_path / "f")
    run_dir = lp_main(["--backbone", key, "--features_dir", str(tmp_path / "f"), "--out_dir", str(tmp_path / "o"),
                       "--num_classes", "4", "--device", "cpu"])
    info = json.loads((run_dir / "run.json").read_text())
    assert info["solver"] == "lbfgs" and info["feat_norm"] is True


@pytest.mark.parametrize("key", NEW_KEYS)
def test_new_backbones_refuse_the_sklearn_solver(tmp_path, key):
    from rft.linear_probe import main as lp_main

    (tmp_path / "f").mkdir()
    _fake_features(tmp_path / "f")
    with pytest.raises(SystemExit, match="lbfgs"):
        lp_main(["--backbone", key, "--features_dir", str(tmp_path / "f"), "--out_dir", str(tmp_path / "o"),
                 "--num_classes", "4", "--solver", "sklearn"])


def test_old_backbones_still_default_to_sklearn(tmp_path):
    import json

    from rft.linear_probe import main as lp_main

    (tmp_path / "f").mkdir()
    _fake_features(tmp_path / "f")
    for key in ("dinov2_vitb14", "clip_vitb16"):
        run_dir = lp_main(["--backbone", key, "--features_dir", str(tmp_path / "f"), "--out_dir", str(tmp_path / "o"),
                           "--num_classes", "4", "--Cs", "1.0", "--no_refine"])
        assert json.loads((run_dir / "run.json").read_text())["solver"] == "sklearn"


# ---- input-size override (Satlas LP @512) ---------------------------------------------------------
def test_input_size_override_changes_only_the_resize_of_the_eval_transform():
    from PIL import Image
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF

    from rft.evaluate import eval_transform

    base, big = eval_transform("satlas_swinv2b"), eval_transform("satlas_swinv2b", 512)
    assert [type(t) for t in base.transforms] == [type(t) for t in big.transforms]
    for a, b in zip(base.transforms, big.transforms):
        if isinstance(a, (T.Resize, T.CenterCrop)):
            assert a.size in (256, [256], (256, 256)) and b.size in (512, [512], (512, 512))
            if isinstance(a, T.Resize):
                assert a.interpolation == b.interpolation == T.InterpolationMode.BICUBIC
        else:
            assert repr(a) == repr(b)   # ToTensor, Normalize(mean 0, std 1): x / 255, unchanged
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    x = big(img)
    want = TF.to_tensor(TF.resize(img, 512, interpolation=T.InterpolationMode.BICUBIC))
    assert x.shape == (3, 512, 512) and torch.equal(x, want)


def test_an_input_size_equal_to_the_backbones_own_is_no_override():
    from rft.features import input_size_override, size_suffix

    assert input_size_override("satlas_swinv2b", None) is None
    assert input_size_override("satlas_swinv2b", 256) is None
    assert input_size_override("satlas_swinv2b", 512) == 512
    assert size_suffix(None) == "" and size_suffix(512) == "_r512"


def test_features_cli_input_size_gets_its_own_directory_and_marker(contract, tmp_path, monkeypatch):
    import json

    from PIL import Image

    from rft.features import main as features_main

    seen = []
    real = extract_split_features

    def spy(model, data_dir, split, out_dir, device, *a, transform=None, **kw):
        seen.append(tuple(transform(Image.new("RGB", (224, 224))).shape))
        return real(model, data_dir, split, out_dir, device, *a, transform=transform, **kw)
    monkeypatch.setattr("rft.features.extract_split_features", spy)
    monkeypatch.chdir(tmp_path)
    features_main(["--backbone", "test_satlas", "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu",
                   "--num_workers", "0", "--splits", "id_val", "--input_size", "512"])
    d = tmp_path / "features" / "test_satlas_r512"
    assert (d / "id_val.npy").exists()
    assert json.loads((d / "input_size.json").read_text()) == dict(backbone="test_satlas", input_size=512)
    assert not (tmp_path / "features" / "test_satlas").exists()   # the default-size cache is never touched
    assert seen == [(3, 512, 512)]


def test_features_cli_refuses_to_mix_input_sizes_in_one_directory(contract, tmp_path):
    from rft.features import main as features_main

    fdir = tmp_path / "f"
    fdir.mkdir()
    _fake_features(fdir)   # default-size features already there, no marker
    with pytest.raises(SystemExit, match="input_size"):
        features_main(["--backbone", "test_satlas", "--data_dir", str(contract), "--out", str(fdir),
                       "--num_classes", "4", "--device", "cpu", "--num_workers", "0", "--splits", "id_val",
                       "--input_size", "512"])


def _sized_features(root, name, backbone, size):
    import json

    d = root / "features" / name
    d.mkdir(parents=True)
    _fake_features(d)
    if size is not None:
        (d / "input_size.json").write_text(json.dumps(dict(backbone=backbone, input_size=size)))
    return d


def test_lp_cli_input_size_names_the_run_r512_and_never_touches_the_default_lp(tmp_path, monkeypatch):
    import json

    from rft.linear_probe import main as lp_main

    monkeypatch.chdir(tmp_path)
    bb = "satlas_swinv2b"
    _sized_features(tmp_path, bb, bb, None)
    _sized_features(tmp_path, f"{bb}_r512", bb, 512)
    base = lp_main(["--backbone", bb, "--out_dir", "o", "--num_classes", "4", "--device", "cpu"])
    before = {p.name: p.read_bytes() for p in base.iterdir()}
    big = lp_main(["--backbone", bb, "--out_dir", "o", "--num_classes", "4", "--device", "cpu", "--input_size", "512"])
    assert base.name == f"lp_{bb}" and big.name == f"lp_{bb}_r512" and big != base
    assert {p.name: p.read_bytes() for p in base.iterdir()} == before
    info = json.loads((big / "run.json").read_text())
    assert info["input_size"] == 512 and info["solver"] == "lbfgs" and info["method"] == "lp"
    assert [r["wd"] for r in json.loads((big / "lp_sweep.json").read_text())] == LBFGS_WDS
    assert "input_size" not in json.loads((base / "run.json").read_text())   # default-size run.json unchanged


def test_lp_cli_refuses_features_of_another_input_size(tmp_path, monkeypatch):
    from rft.linear_probe import main as lp_main

    monkeypatch.chdir(tmp_path)
    bb = "satlas_swinv2b"
    plain = _sized_features(tmp_path, "plain", bb, None)
    big = _sized_features(tmp_path, "big", bb, 512)
    with pytest.raises(SystemExit, match="input_size"):   # --input_size 512 on default-size features
        lp_main(["--backbone", bb, "--features_dir", str(plain), "--out_dir", "o", "--num_classes", "4",
                 "--input_size", "512"])
    with pytest.raises(SystemExit, match="input_size"):   # default-size LP on 512 features
        lp_main(["--backbone", bb, "--features_dir", str(big), "--out_dir", "o", "--num_classes", "4"])
