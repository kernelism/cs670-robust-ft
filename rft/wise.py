"""WiSE-FT: theta(alpha) = (1 - alpha) * theta0 + alpha * theta1 over every parameter (backbone and head).

DINOv2: theta0 = pretrained backbone + LP head, theta1 = the LP-FT model (so alpha=1 is LP-FT).
CLIP:   theta0 = pretrained backbone + zero-shot head file (or the LP head for the LP-start variant).

  python -m rft.wise --backbone dinov2_vitb14 --lp_head outputs/lp_dinov2_vitb14/head.pt \
      --ft_ckpt checkpoints/<lpft run>/best.pt --run wise_<lpft run>
writes outputs/<run>/a<alpha>/{preds_<split>.parquet, run.json}; alphas already done are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import EVAL_SPLITS, load_metadata
from .evaluate import eval_transform, predict
from .models import build_classifier, load_head, merged_state_dict
from .utils import get_device, resolve_data_dir, write_json

ALPHAS = [round(i / 10, 1) for i in range(11)]


def interpolate(theta0: dict, theta1: dict, alpha: float) -> dict:
    if set(theta0) != set(theta1):
        raise ValueError(f"state dicts differ: {sorted(set(theta0) ^ set(theta1))[:5]}")
    out = {}
    for k, v0 in theta0.items():
        v1 = theta1[k]
        if v0.shape != v1.shape:
            raise ValueError(f"shape mismatch for {k}: {tuple(v0.shape)} vs {tuple(v1.shape)}")
        if v0.is_floating_point():
            if alpha == 0.0:
                out[k] = v0.clone()
            elif alpha == 1.0:
                out[k] = v1.clone()
            else:
                out[k] = (1.0 - alpha) * v0 + alpha * v1.to(v0.dtype)
        else:
            out[k] = v1.clone()
    return out


def theta0_state(backbone: str, num_classes: int, head_path):
    m = build_classifier(backbone, num_classes, pretrained=True)
    load_head(m, head_path)
    return merged_state_dict(m), m.feat_norm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--lp_head", required=True, help="head for theta0 (LP head, or CLIP zero-shot head)")
    ap.add_argument("--ft_ckpt", required=True, help="theta1 weights (best.pt of the fine-tuned run)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    ap.add_argument("--eval_splits", nargs="+", default=list(EVAL_SPLITS))
    ap.add_argument("--data_dir")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--num_classes", type=int, default=62)
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    device = get_device(a.device)
    data_dir = resolve_data_dir(a.data_dir)
    meta = load_metadata(data_dir)

    theta0, fn0 = theta0_state(a.backbone, a.num_classes, a.lp_head)
    ck = torch.load(a.ft_ckpt, map_location="cpu", weights_only=False)
    theta1 = ck["model"]
    fn1 = bool(ck.get("feat_norm", False))
    if fn0 != fn1:
        raise SystemExit(f"feat_norm differs between theta0 ({fn0}) and theta1 ({fn1})")
    model = build_classifier(a.backbone, a.num_classes, pretrained=False, feat_norm=fn0)
    tf = eval_transform(a.backbone)
    for alpha in a.alphas:
        alpha = round(float(alpha), 4)
        run_dir = Path(a.out_dir) / a.run / f"a{alpha:.1f}"
        if all((run_dir / f"preds_{s}.parquet").exists() for s in a.eval_splits):
            print(f"alpha={alpha}: done, skipping")
            continue
        print(f"alpha={alpha}", flush=True)
        model.load_state_dict(interpolate(theta0, theta1, alpha))
        predict(model, data_dir, run_dir, a.eval_splits, tf, device, a.batch_size, a.num_workers, meta=meta)
        write_json(dict(method="wise", backbone=a.backbone, alpha=alpha, lp_head=a.lp_head, ft_ckpt=a.ft_ckpt,
                        ft_method=ck.get("method"), lr=ck.get("lr"), seed=ck.get("seed"),
                        train_subset=ck.get("train_subset"), lora_rank=ck.get("lora_rank"),
                        wise_group=a.run), run_dir / "run.json")


if __name__ == "__main__":
    main()
