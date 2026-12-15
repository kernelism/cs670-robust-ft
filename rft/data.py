"""Dataset over the PLAN.md data contract: metadata.parquet + images/<split>.zip of <idx>.jpg."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

SPLITS = ("train", "id_val", "id_test", "val", "test")
EVAL_SPLITS = ("id_val", "id_test", "val", "test")
ID_SPLITS = ("train", "id_val", "id_test")


def load_metadata(root: str | Path) -> pd.DataFrame:
    meta = pd.read_parquet(Path(root) / "metadata.parquet")
    return meta.sort_values("idx").reset_index(drop=True)


AUGS = ("flip", "rrc")


def build_transform(mean, std, train: bool, input_size: int = 224, aug: str = "flip"):
    """Images are stored at 224x224.
      aug='flip' (default, the old recipe): horizontal flip only; resized (bicubic) to input_size first
                 if the backbone wants another size (Satlas: 256).
      aug='rrc'  (matched recipe, Parthav's CLIP recipe): RandomResizedCrop(input_size, scale=(0.5, 1),
                 bicubic, default ratio 3/4..4/3) + horizontal flip.
      eval:      ToTensor + Normalize, after a bicubic resize to input_size when it is not 224.
    The same transform is used for every method of a backbone."""
    if aug not in AUGS:
        raise ValueError(f"unknown aug {aug!r}; expected one of {AUGS}")
    input_size = int(input_size)
    bicubic = T.InterpolationMode.BICUBIC
    resize = [T.Resize(input_size, interpolation=bicubic), T.CenterCrop(input_size)] if input_size != 224 else []
    if not train:
        ops = resize
    elif aug == "rrc":
        ops = [T.RandomResizedCrop(input_size, scale=(0.5, 1.0), interpolation=bicubic), T.RandomHorizontalFlip()]
    else:
        ops = resize + [T.RandomHorizontalFlip()]
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


class FMoWDataset(Dataset):
    """Returns (image, y, idx). The zip is opened lazily, once per process, so DataLoader
    workers (fork or spawn) each get their own handle."""

    def __init__(self, root, split: str, transform=None, indices=None, meta: pd.DataFrame | None = None):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        meta = load_metadata(self.root) if meta is None else meta
        meta = meta[meta.split == split]
        if indices is not None:
            meta = meta[meta.idx.isin(set(int(i) for i in indices))]
        self.meta = meta.reset_index(drop=True)
        self._idx = self.meta.idx.to_numpy()
        self._y = self.meta.y.to_numpy()
        self.zip_path = self.root / "images" / f"{split}.zip"
        self._zf = None
        self._pid = None

    def __len__(self):
        return len(self.meta)

    def _zip(self) -> zipfile.ZipFile:
        if self._zf is None or self._pid != os.getpid():
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._pid = os.getpid()
        return self._zf

    def load_image(self, i: int) -> Image.Image:
        data = self._zip().read(f"{int(self._idx[i])}.jpg")
        return Image.open(io.BytesIO(data)).convert("RGB")

    def __getitem__(self, i):
        img = self.load_image(i)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self._y[i]), int(self._idx[i])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_zf"] = None
        state["_pid"] = None
        return state


def stratified_subset(train_meta: pd.DataFrame, n: int, seed: int = 0) -> np.ndarray:
    """Pick n training indices with per-class counts proportional to the class frequencies
    (largest-remainder rounding, at least one per class when n allows). Deterministic in seed.
    Returns sorted `idx` values."""
    df = train_meta[["idx", "y"]].sort_values("idx")
    if n >= len(df):
        return df.idx.to_numpy()
    counts = df.y.value_counts().sort_index()
    quota = counts * n / len(df)
    alloc = np.floor(quota).astype(int)
    if n >= len(counts):
        alloc = alloc.clip(lower=1)
    remainder = n - int(alloc.sum())
    if remainder > 0:
        order = (quota - np.floor(quota)).sort_values(ascending=False, kind="stable").index
        for c in order[:remainder]:
            alloc[c] += 1
    elif remainder < 0:  # the min-1 clip overshot; take back from the largest classes
        for c in (alloc - quota).sort_values(ascending=False, kind="stable").index[: -remainder]:
            alloc[c] -= 1
    rng = np.random.default_rng(seed)
    picked = []
    for c, k in alloc.items():
        pool = df.idx[df.y == c].to_numpy()
        picked.append(rng.choice(pool, size=min(int(k), len(pool)), replace=False))
    return np.sort(np.concatenate(picked))


def make_loader(ds, batch_size, shuffle, num_workers, device, seed=0, drop_last=False):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=drop_last,
        generator=g,
    )
