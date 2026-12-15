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


# ---- input_size / aug (matched recipe) ------------------------------------------------------------
from torchvision import transforms as T  # noqa: E402


def _ops(tf):
    return [type(op).__name__ for op in tf.transforms]


def test_default_transform_is_the_old_one():
    for train in (True, False):
        assert _ops(build_transform(MEAN, STD, train=train)) == _ops(
            build_transform(MEAN, STD, train=train, input_size=224, aug="flip"))
    assert _ops(build_transform(MEAN, STD, train=True)) == ["RandomHorizontalFlip", "ToTensor", "Normalize"]
    assert _ops(build_transform(MEAN, STD, train=False)) == ["ToTensor", "Normalize"]


@pytest.mark.parametrize("size", [224, 256])
def test_rrc_is_bicubic_random_resized_crop_scale_half_to_one_plus_flip(contract, size):
    tf = build_transform(MEAN, STD, train=True, input_size=size, aug="rrc")
    assert _ops(tf) == ["RandomResizedCrop", "RandomHorizontalFlip", "ToTensor", "Normalize"]
    rrc = tf.transforms[0]
    assert tuple(rrc.size) == (size, size) and tuple(rrc.scale) == (0.5, 1.0)
    assert rrc.interpolation == T.InterpolationMode.BICUBIC
    assert tuple(rrc.ratio) == pytest.approx((3 / 4, 4 / 3))  # torchvision default, as in Parthav's recipe
    img = FMoWDataset(contract, "train", None).load_image(0)
    torch.manual_seed(0)
    outs = [tf(img) for _ in range(10)]
    assert all(o.shape == (3, size, size) for o in outs)
    assert len({tuple(o.flatten()[:50].tolist()) for o in outs}) > 2  # crops, not just flips


def test_eval_transform_resizes_bicubic_to_the_input_size(contract):
    img = FMoWDataset(contract, "id_val", None).load_image(0)
    x = build_transform(MEAN, STD, train=False, input_size=256)(img)
    assert x.shape == (3, 256, 256)
    ref = img.resize((256, 256), resample=__import__("PIL").Image.BICUBIC)
    ref = (torch.from_numpy(np.asarray(ref, dtype=np.float32) / 255.0).permute(2, 0, 1) - 0.5) / 0.25
    assert torch.allclose(x, ref, atol=1e-5)


def test_flip_aug_at_a_larger_input_size_resizes_then_flips(contract):
    img = FMoWDataset(contract, "train", None).load_image(0)
    tf = build_transform(MEAN, STD, train=True, input_size=256, aug="flip")
    assert _ops(tf)[-3:] == ["RandomHorizontalFlip", "ToTensor", "Normalize"]
    assert tf(img).shape == (3, 256, 256)


def test_unknown_aug_is_rejected():
    with pytest.raises(ValueError, match="aug"):
        build_transform(MEAN, STD, train=True, aug="mixup")


def test_eval_transform_of_a_backbone_follows_backbone_spec(contract, monkeypatch):
    import rft.evaluate as ev

    spec = dict(input_size=256, mean=MEAN, std=STD, family="satlas", has_text_tower=False)
    monkeypatch.setattr(ev, "backbone_spec", lambda name: spec)
    img = FMoWDataset(contract, "id_val", None).load_image(0)
    assert ev.eval_transform("anything")(img).shape == (3, 256, 256)
    ref = build_transform(MEAN, STD, train=False, input_size=256)(img)
    assert torch.equal(ev.eval_transform("anything")(img), ref)


def test_backbone_spec_of_old_backbones_is_224_and_their_norm_stats():
    from rft.models import backbone_spec, model_norm_stats

    for name in ("dinov2_vitb14", "clip_vitb16", "test_vit"):
        s = backbone_spec(name)
        assert s["input_size"] == 224
        assert (tuple(s["mean"]), tuple(s["std"])) == model_norm_stats(name)
