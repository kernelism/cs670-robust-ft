import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from rft.data import EVAL_SPLITS, build_transform
from rft.evaluate import predict, read_preds, write_preds
from rft.models import build_classifier


def test_preds_parquet_schema(tmp_path):
    logits = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)
    p = write_preds(tmp_path / "run", "test", idx=np.arange(5) + 10, y=np.array([0, 1, 2, 0, 1]), logits=logits)
    assert p == tmp_path / "run" / "preds_test.parquet"
    df = pd.read_parquet(p)
    assert list(df.columns) == ["idx", "split", "y", "pred", "logits"]
    assert (df.split == "test").all()
    assert (df.pred.to_numpy() == logits.argmax(1)).all()
    assert np.allclose(np.stack(df.logits.to_numpy()), logits)
    schema = pq.read_schema(p)
    assert str(schema.field("idx").type) == "int64" and str(schema.field("pred").type) == "int64"


def test_read_preds_returns_logit_matrix(tmp_path):
    logits = np.eye(3, dtype=np.float32)
    write_preds(tmp_path, "id_val", np.arange(3), np.arange(3), logits)
    df, L = read_preds(tmp_path / "preds_id_val.parquet", with_logits=True)
    assert L.shape == (3, 3) and np.allclose(L, logits)


def test_predict_writes_every_eval_split(contract, tmp_path):
    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4, pretrained=False)
    tf = build_transform((0.5,) * 3, (0.5,) * 3, train=False)
    out = predict(m, contract, tmp_path / "r", EVAL_SPLITS, tf, torch.device("cpu"), batch_size=8, num_workers=0)
    for s in EVAL_SPLITS:
        df = pd.read_parquet(tmp_path / "r" / f"preds_{s}.parquet")
        assert len(df) == 16 or (s == "test" and len(df) == 24)
    assert set(out) == set(EVAL_SPLITS)


def test_head_only_eval_is_labelled_zeroshot_with_head_hash(contract, tmp_path):
    import json

    from rft.evaluate import main as eval_main
    from rft.models import head_hash, save_head

    head = save_head(tmp_path / "zs.pt", torch.randn(4, 64), torch.zeros(4), backbone="test_vit", feat_norm=True)
    eval_main(["--backbone", "test_vit", "--head", str(head), "--run", "zs", "--out_dir", str(tmp_path / "o"),
               "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu", "--num_workers", "0",
               "--splits", "test"])
    meta = json.loads((tmp_path / "o" / "zs" / "run.json").read_text())
    assert meta["method"] == "zeroshot" and meta["head_hash"] == head_hash(head)
