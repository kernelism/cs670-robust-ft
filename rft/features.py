"""Extract frozen pooled features (the same tensor the classifier head sees) for every split.

  python -m rft.features --backbone dinov2_vitb14            # -> features/dinov2_vitb14/<split>.npy
Files per split: <split>.npy (float32 N x D), <split>_idx.npy, <split>_y.npy. Existing splits are skipped.
--weights_log PATH: write {backbone, files: {label: {path, sha256}}} of the pretrained weight files used (and print it).
--input_size N: override the backbone_spec input size (only the eval resize changes: bicubic 224 -> N, then the
backbone's usual normalisation; readout unchanged). Part of the run identity: default out features/<backbone>_rN, and
input_size.json ({backbone, input_size}) is written next to the features (rft.linear_probe checks it). An N equal to
the backbone's own size is no override.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import SPLITS, FMoWDataset, load_metadata, make_loader, stratified_subset
from .evaluate import eval_transform
from .models import backbone_spec, build_classifier, weight_sha256
from .utils import autocast, default_num_workers, get_device, resolve_data_dir, write_json

INPUT_SIZE_FILE = "input_size.json"


def input_size_override(backbone: str, input_size) -> int | None:
    """None when there is no override (None, or the backbone's own backbone_spec input size), else the size."""
    if input_size is None or int(input_size) == int(backbone_spec(backbone)["input_size"]):
        return None
    return int(input_size)


def size_suffix(override: int | None) -> str:
    """Run-identity suffix of an input-size override: '' or '_r<N>' (features_<bb>_r512, lp_<bb>_r512)."""
    return f"_r{int(override)}" if override is not None else ""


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
    ap.add_argument("--input_size", type=int, help="override the backbone_spec input size (default: the backbone's)")
    a = ap.parse_args(argv)
    device = get_device(a.device)
    data_dir = resolve_data_dir(a.data_dir)
    size = input_size_override(a.backbone, a.input_size)
    name = a.backbone + size_suffix(size)
    out = Path(a.out or (f"features/{name}_sub{a.subset}" if a.subset else f"features/{name}"))
    model = build_classifier(a.backbone, a.num_classes, pretrained=True)
    meta = load_metadata(data_dir)
    transform = eval_transform(a.backbone, size)
    print(f"device={device} backbone={a.backbone} feat_dim={model.feat_dim} "
          f"input_size={size or backbone_spec(a.backbone)['input_size']} -> {out}")
    if size is not None:
        check_size_marker(out, a.backbone, size, create=True)
    if a.weights_log:
        files = weight_sha256(a.backbone)
        write_json(dict(backbone=a.backbone, files=files), a.weights_log)
        for label, f in files.items():
            print(f"  weights {label}: sha256 {f['sha256']}" + (f" (zip {f['zip_sha256']})" if f.get("zip_sha256") else ""))
    for split in a.splits:
        keep = stratified_subset(meta[meta.split == split], a.subset, 0) if a.subset else None
        extract_split_features(model, data_dir, split, out, device, a.batch_size, a.num_workers,
                               transform=transform, meta=meta, overwrite=a.overwrite, indices=keep)


def check_size_marker(fdir, backbone: str, size: int | None, create: bool = False) -> None:
    """Features of an input-size override carry input_size.json; refuse to mix sizes in one directory."""
    p = Path(fdir) / INPUT_SIZE_FILE
    want = dict(backbone=backbone, input_size=size)
    if p.exists():
        got = json.loads(p.read_text())
        if got != want:
            raise SystemExit(f"{fdir} holds features of {got}, not {want}")
    elif size is not None and not create:
        raise SystemExit(f"{fdir} has no {INPUT_SIZE_FILE}: not features extracted with --input_size {size}")
    elif size is not None:
        if any(Path(fdir).glob("*.npy")):
            raise SystemExit(f"{fdir} already holds features without {INPUT_SIZE_FILE}; refusing to add "
                             f"--input_size {size} features to it")
        write_json(want, p)


if __name__ == "__main__":
    main()
