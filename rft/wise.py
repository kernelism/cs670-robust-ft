"""WiSE-FT: theta(alpha) = (1 - alpha) * theta0 + alpha * theta1 over every parameter (backbone and head).

DINOv2: theta0 = pretrained backbone + LP head, theta1 = the LP-FT model (so alpha=1 is LP-FT).
CLIP:   theta0 = pretrained backbone + zero-shot head file (or the LP head for the LP-start variant).

  python -m rft.wise --backbone dinov2_vitb14 --lp_head outputs/lp_dinov2_vitb14/head.pt \
      --ft_ckpt checkpoints/<lpft run>/best.pt --run wise_<lpft run>
writes outputs/<run>/a<alpha>/{preds_<split>.parquet, run.json}; alphas already done are skipped.
--ft_ckpt is the checkpoint the fine-tuned run was evaluated with: best.pt (keep=best) or final.pt (keep=last).
The alpha grid is --alphas, else the config's wise_alphas (--config), else 0, 0.1, ..., 1.
--deadline (absolute unix time): stop cleanly before an alpha that would end after it (estimated from the slowest
alpha so far); a rerun picks up the remaining alphas.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .data import EVAL_SPLITS, load_metadata
from .evaluate import eval_transform, predict, read_preds
from .models import build_classifier, head_hash, load_head, merged_state_dict
from .utils import get_device, load_yaml, resolve_data_dir, write_json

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


def lp_agreement(wise_dir: Path, lp_dir: Path):
    """alpha=0 is pretrained backbone + LP head run on images; it must reproduce the LP run's preds
    (computed from cached features). Returns the id_val agreement, or None without an LP run."""
    lp_p, w_p = lp_dir / "preds_id_val.parquet", wise_dir / "preds_id_val.parquet"
    if not (lp_p.exists() and w_p.exists()):
        print(f"alpha=0 check: no {lp_p} to compare with; skipped")
        return None
    m = read_preds(w_p).merge(read_preds(lp_p), on="idx", suffixes=("_w", "_lp"))
    agree = float((m.pred_w == m.pred_lp).mean()) if len(m) else float("nan")
    if not agree >= 0.99:
        bar = "!" * 78
        print(f"{bar}\nWARNING: alpha=0 (pretrained + LP head) agrees with the LP run's id_val preds on only "
              f"{agree:.2%} of {len(m)} images.\nThe image path and the feature path differ (preprocessing, "
              f"weights or head). Do not trust this sweep until this is explained.\n{bar}", flush=True)
    else:
        print(f"alpha=0 check: {agree:.2%} id_val agreement with {lp_dir.name} ({len(m)} images)")
    return agree


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--lp_head", required=True, help="head for theta0 (LP head, or CLIP zero-shot head)")
    ap.add_argument("--ft_ckpt", required=True,
                    help="theta1 weights (best.pt of a keep=best run, final.pt of a keep=last run)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--alphas", type=float, nargs="+", help="default: the config's wise_alphas, else ALPHAS")
    ap.add_argument("--config", help="finetune YAML; its wise_alphas (if any) is the default --alphas")
    ap.add_argument("--eval_splits", nargs="+", default=list(EVAL_SPLITS))
    ap.add_argument("--data_dir")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--num_classes", type=int, default=62)
    ap.add_argument("--device")
    ap.add_argument("--deadline", type=float, help="absolute unix time; no alpha is started that would end after it")
    ap.add_argument("--allow_head_mismatch", action="store_true",
                    help="allow a theta1 that was not initialised from --lp_head (e.g. WiSE on plain FT)")
    a = ap.parse_args(argv)
    alphas = a.alphas or load_yaml(a.config).get("wise_alphas") or ALPHAS
    device = get_device(a.device)
    data_dir = resolve_data_dir(a.data_dir)
    meta = load_metadata(data_dir)

    h0 = head_hash(a.lp_head)
    ck = torch.load(a.ft_ckpt, map_location="cpu", weights_only=False)
    h1 = ck.get("init_head_hash")
    if h1 != h0 and not a.allow_head_mismatch:
        raise SystemExit(f"theta1 ({a.ft_ckpt}) was initialised from init_head hash {h1!r} "
                         f"({ck.get('init_head')}), but --lp_head has hash {h0!r}. theta0 and theta1 must share "
                         f"the head; pass --allow_head_mismatch to interpolate anyway.")
    theta0, fn0 = theta0_state(a.backbone, a.num_classes, a.lp_head)
    bias = torch.load(a.lp_head, map_location="cpu", weights_only=False)["bias"]
    max_bias = float(bias.abs().max())
    print(f"theta0 head {a.lp_head} (hash {h0}): max |bias| = {max_bias:.4g}")
    theta1 = ck["model"]
    ft_method = ck.get("method")
    label = "wise_zs" if ft_method == "ft_zs" else "wise"
    fn1 = bool(ck.get("feat_norm", False))
    if fn0 != fn1:
        raise SystemExit(f"feat_norm differs between theta0 ({fn0}) and theta1 ({fn1})")
    model = build_classifier(a.backbone, a.num_classes, pretrained=False, feat_norm=fn0)
    tf = eval_transform(a.backbone)
    took = []
    for alpha in alphas:
        alpha = round(float(alpha), 4)
        run_dir = Path(a.out_dir) / a.run / f"a{alpha:.1f}"
        if all((run_dir / f"preds_{s}.parquet").exists() for s in a.eval_splits):
            print(f"alpha={alpha}: done, skipping")
            continue
        if a.deadline and took and time.time() + max(took) > a.deadline:
            left = [x for x in alphas if round(float(x), 4) >= alpha]
            print(f"deadline: stopping before alpha={alpha} ({(a.deadline - time.time()) / 60:.1f} min left, an alpha "
                  f"takes up to {max(took) / 60:.1f} min); rerun to do alphas {left}", flush=True)
            return
        print(f"alpha={alpha}", flush=True)
        t_alpha = time.time()
        model.load_state_dict(interpolate(theta0, theta1, alpha))
        predict(model, data_dir, run_dir, a.eval_splits, tf, device, a.batch_size, a.num_workers, meta=meta)
        took.append(time.time() - t_alpha)
        info = dict(method=label, backbone=a.backbone, alpha=alpha, lp_head=a.lp_head, ft_ckpt=a.ft_ckpt,
                    theta0_head_hash=h0, theta1_init_head_hash=h1, head_mismatch_allowed=h1 != h0,
                    ft_method=ft_method, lr=ck.get("lr"), seed=ck.get("seed"),
                    train_subset=ck.get("train_subset"), lora_rank=ck.get("lora_rank"),
                    wise_group=a.run, head_max_abs_bias=max_bias)
        if alpha == 0.0:
            info["lp_agreement_id_val"] = lp_agreement(run_dir, Path(a.lp_head).parent)
        write_json(info, run_dir / "run.json")


if __name__ == "__main__":
    main()
