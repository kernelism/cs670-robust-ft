"""Extract frozen pooled features (the same tensor the classifier head sees) for every split.

  python -m rft.features --backbone dinov2_vitb14            # -> features/dinov2_vitb14/<split>.npy
Files per split: <split>.npy (float32 N x D), <split>_idx.npy, <split>_y.npy. Existing splits are skipped.
--weights_log PATH: write {backbone, files: {label: {path, sha256}}} of the pretrained weight files used (and print it).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import SPLITS, FMoWDataset, load_metadata, make_loader, stratified_subset
from .evaluate import eval_transform
from .models import build_classifier, weight_sha256
from .utils import autocast, default_num_workers, get_device, resolve_data_dir, write_json


def _paths(out_dir, split):
    out_dir = Path(out_dir)
    return out_dir / f"{split}.npy", out_dir / f"{split}_idx.npy", out_dir / f"{split}_y.npy"


@torch.no_grad()
def extract_split_features(model, data_dir, split, out_dir, device, batch_size=128, num_workers=None,
                           transform=None, meta=None, overwrite=False, indices=None):
    fx, fi, fy = _paths(out_dir, split)
    if fx.exists() and fi.exists() and fy.exists() and not overwrite:
        print(f"  {split}: cached at {fx}")
        return fx
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    transform = transform or eval_transform(model.backbone_name)
    ds = FMoWDataset(data_dir, split, transform, meta=meta, indices=indices)
    nw = default_num_workers(device) if num_workers is None else num_workers
    loader = make_loader(ds, batch_size, shuffle=False, num_workers=nw, device=device)
    model.eval().to(device)
    feats, ys, idxs = [], [], []
    for x, y, idx in tqdm(loader, desc=f"features {split}", mininterval=10):
        with autocast(device):
            f = model.backbone(x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        ys.append(y)
        idxs.append(idx)
    X = torch.cat(feats).numpy().astype(np.float32)
    # write idx/y first and the feature matrix last, so a crash never leaves a "cached" split
    np.save(fi, torch.cat(idxs).numpy().astype(np.int64))
    np.save(fy, torch.cat(ys).numpy().astype(np.int64))
    tmp = fx.with_name(fx.stem + ".tmp.npy")
    np.save(tmp, X)
    tmp.replace(fx)
    print(f"  {split}: {X.shape} -> {fx}")
    return fx


def load_features(feat_dir, split, mmap: bool = False):
    fx, fi, fy = _paths(feat_dir, split)
    X = np.load(fx, mmap_mode="r" if mmap else None)
    return X, np.load(fi), np.load(fy)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--data_dir")
    ap.add_argument("--out", help="default features/<backbone> (features/<backbone>_sub<N> with --subset)")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--num_classes", type=int, default=62)
    ap.add_argument("--device")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--subset", type=int, help="smoke tests: stratified N images per split (seed 0)")
    ap.add_argument("--weights_log", help="JSON file for the sha256 of the pretrained weight files")
    a = ap.parse_args(argv)
    device = get_device(a.device)
    data_dir = resolve_data_dir(a.data_dir)
    out = Path(a.out or (f"features/{a.backbone}_sub{a.subset}" if a.subset else f"features/{a.backbone}"))
    model = build_classifier(a.backbone, a.num_classes, pretrained=True)
    meta = load_metadata(data_dir)
    print(f"device={device} backbone={a.backbone} feat_dim={model.feat_dim} -> {out}")
    if a.weights_log:
        files = weight_sha256(a.backbone)
        write_json(dict(backbone=a.backbone, files=files), a.weights_log)
        for label, f in files.items():
            print(f"  weights {label}: sha256 {f['sha256']}" + (f" (zip {f['zip_sha256']})" if f.get("zip_sha256") else ""))
    for split in a.splits:
        keep = stratified_subset(meta[meta.split == split], a.subset, 0) if a.subset else None
        extract_split_features(model, data_dir, split, out, device, a.batch_size, a.num_workers,
                               meta=meta, overwrite=a.overwrite, indices=keep)


if __name__ == "__main__":
    main()
