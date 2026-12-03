import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from rft.data import FMoWDataset, build_transform, load_metadata, stratified_subset


MEAN, STD = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)


def test_metadata_has_contract_columns(contract):
    meta = load_metadata(contract)
    for col in ["idx", "split", "y", "category", "region", "region_name", "year"]:
        assert col in meta.columns
    assert set(meta.split) == {"train", "id_val", "id_test", "val", "test"}


def test_dataset_returns_image_label_idx(contract):
    ds = FMoWDataset(contract, "id_val", build_transform(MEAN, STD, train=False))
    meta = load_metadata(contract)
    assert len(ds) == (meta.split == "id_val").sum()
    x, y, idx = ds[0]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    row = meta[meta.idx == idx].iloc[0]
    assert row.split == "id_val" and int(row.y) == y


def test_zip_is_opened_lazily_and_dataset_pickles(contract):
    ds = FMoWDataset(contract, "train", build_transform(MEAN, STD, train=False))
    assert ds._zf is None
    ds[0]
    assert ds._zf is not None
    clone = pickle.loads(pickle.dumps(ds))
    assert clone._zf is None
    assert torch.equal(clone[0][0], ds[0][0])


def test_dataloader_with_workers_sees_every_example_once(contract):
    ds = FMoWDataset(contract, "test", build_transform(MEAN, STD, train=False))
    dl = DataLoader(ds, batch_size=5, num_workers=2)
    seen = torch.cat([idx for _, _, idx in dl]).tolist()
    assert sorted(seen) == sorted(ds.meta.idx.tolist())


def test_eval_transform_normalises_with_given_stats(contract):
    ds = FMoWDataset(contract, "id_val", build_transform(MEAN, STD, train=False))
    raw = FMoWDataset(contract, "id_val", None)
    img, _, _ = raw[0]
    ref = (torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1) - 0.5) / 0.25
    assert torch.allclose(ds[0][0], ref, atol=1e-5)


def test_train_transform_is_hflip_only(contract):
    ev = FMoWDataset(contract, "train", build_transform(MEAN, STD, train=False))
    x = ev[0][0]
    torch.manual_seed(0)
    tr = build_transform(MEAN, STD, train=True)
    outs = {tuple(tr(ev.load_image(0)).flatten()[:50].tolist()) for _ in range(20)}
    allowed = {tuple(x.flatten()[:50].tolist()), tuple(torch.flip(x, dims=[2]).flatten()[:50].tolist())}
    assert outs <= allowed and len(outs) == 2


def test_dataset_can_be_restricted_to_given_indices(contract):
    meta = load_metadata(contract)
    keep = meta[meta.split == "train"].idx.tolist()[:7]
    ds = FMoWDataset(contract, "train", None, indices=keep)
    assert sorted(ds.meta.idx.tolist()) == sorted(keep)


def _toy_train(n_per_class=(50, 30, 15, 5)):
    ys = np.concatenate([[c] * n for c, n in enumerate(n_per_class)])
    return pd.DataFrame({"idx": np.arange(len(ys)) * 3 + 7, "y": ys})


def test_stratified_subset_is_deterministic():
    df = _toy_train()
    a = stratified_subset(df, 40, seed=0)
    b = stratified_subset(df, 40, seed=0)
    c = stratified_subset(df, 40, seed=1)
    assert list(a) == list(b)
    assert list(a) != list(c)
    assert len(a) == 40 and len(set(a)) == 40


def test_stratified_subset_keeps_class_proportions():
    df = _toy_train()
    sub = stratified_subset(df, 40, seed=0)
    counts = df.set_index("idx").loc[sub].y.value_counts().sort_index()
    expected = df.y.value_counts().sort_index() * 40 / len(df)
    assert (np.abs(counts - expected) < 1.0 + 1e-9).all()
    assert set(counts.index) == {0, 1, 2, 3}


def test_stratified_subset_larger_than_data_returns_all():
    df = _toy_train()
    assert sorted(stratified_subset(df, 10_000, seed=0)) == sorted(df.idx)
