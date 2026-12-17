"""Per-example predictions. Every eval writes outputs/<run>/preds_<split>.parquet with
columns (idx, split, y, pred, logits); all metrics are computed from these files.

CLI (evaluate a fine-tuned checkpoint, or pretrained backbone + a head file):
  python -m rft.evaluate --backbone dinov2_vitb14 --ckpt checkpoints/<run>/best.pt --run <run>
  python -m rft.evaluate --backbone clip_vitb16 --head zeroshot_head.pt --run clip_zeroshot
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from .data import EVAL_SPLITS, FMoWDataset, build_transform, load_metadata, make_loader
from .models import backbone_spec, build_classifier, head_hash, load_head
from .utils import autocast, default_num_workers, get_device, resolve_data_dir, write_json


def write_preds(run_dir, split: str, idx, y, logits) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logits = np.asarray(logits, dtype=np.float32)
    n, k = logits.shape
    table = pa.table(
        {
            "idx": pa.array(np.asarray(idx, dtype=np.int64)),
            "split": pa.array([split] * n, type=pa.string()),
            "y": pa.array(np.asarray(y, dtype=np.int64)),
            "pred": pa.array(logits.argmax(1).astype(np.int64)),
            "logits": pa.FixedSizeListArray.from_arrays(pa.array(logits.reshape(-1)), k),
        }
    )
    path = run_dir / f"preds_{split}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path


def read_preds(path, with_logits: bool = False):
    cols = None if with_logits else ["idx", "split", "y", "pred"]
    df = pq.read_table(path, columns=cols).to_pandas()
    if not with_logits:
        return df
    L = np.stack(df.pop("logits").to_numpy()).astype(np.float32)
    return df, L


@torch.no_grad()
def predict_logits(model, loader, device, desc="eval"):
    model.eval().to(device)
    out_logits, out_y, out_idx = [], [], []
    for x, y, idx in tqdm(loader, desc=desc, leave=False, mininterval=10):
        x = x.to(device, non_blocking=True)
        with autocast(device):
            logits = model(x)
        out_logits.append(logits.float().cpu())
        out_y.append(y)
        out_idx.append(idx)
    return torch.cat(out_logits).numpy(), torch.cat(out_y).numpy(), torch.cat(out_idx).numpy()


def predict(model, data_dir, run_dir, splits, transform, device, batch_size=128, num_workers=None, meta=None):
    meta = load_metadata(data_dir) if meta is None else meta
    nw = default_num_workers(device) if num_workers is None else num_workers
    paths, accs = {}, {}
    for split in splits:
        ds = FMoWDataset(data_dir, split, transform, meta=meta)
        loader = make_loader(ds, batch_size, shuffle=False, num_workers=nw, device=device)
        logits, y, idx = predict_logits(model, loader, device, desc=split)
        paths[split] = write_preds(run_dir, split, idx, y, logits)
        accs[split] = float((logits.argmax(1) == y).mean())
        print(f"  {split}: acc={accs[split]:.4f} (n={len(y)})", flush=True)
    return paths


def eval_transform(backbone: str, input_size: int | None = None):
    """The backbone's eval transform; input_size overrides only the resize target (None = backbone_spec's)."""
    spec = backbone_spec(backbone)
    return build_transform(spec["mean"], spec["std"], train=False,
                           input_size=spec["input_size"] if input_size is None else int(input_size))


def load_model_weights(model, ckpt_path):
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = obj["model"] if "model" in obj else obj
    model.load_state_dict(sd, strict=True)
    if "feat_norm" in obj:
        model.feat_norm = bool(obj["feat_norm"])
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", help="model weights file (best.pt / final.pt from finetune)")
    ap.add_argument("--head", help="head file to put on the pretrained backbone (LP or zero-shot)")
    ap.add_argument("--data_dir")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS))
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--num_classes", type=int, default=62)
    ap.add_argument("--device")
    ap.add_argument("--method", help="label for analysis; default zeroshot for --head alone, else eval")
    a = ap.parse_args(argv)
    device = get_device(a.device)
    data_dir = resolve_data_dir(a.data_dir)
    model = build_classifier(a.backbone, a.num_classes, pretrained=not a.ckpt)
    if a.ckpt:
        load_model_weights(model, a.ckpt)
    if a.head:
        load_head(model, a.head)
    run_dir = Path(a.out_dir) / a.run
    predict(model, data_dir, run_dir, a.splits, eval_transform(a.backbone), device, a.batch_size, a.num_workers)
    method = a.method or ("zeroshot" if a.head and not a.ckpt else "eval")
    write_json(dict(method=method, backbone=a.backbone, ckpt=a.ckpt, head=a.head,
                    head_hash=head_hash(a.head) if a.head else None, seed=0), run_dir / "run.json")


if __name__ == "__main__":
    main()
