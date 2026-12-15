"""Real-weight smoke test per backbone: load (missing/unexpected keys), feature sanity, zero-shot, 2 train steps.

  python scripts/smoke_backbones.py --device mps --data_dir ~/data/fmow/compact --keys dinov3_vitl16_sat clip_vitl14

Per key, in this order:
  1. build Classifier(pretrained=True, feat_norm=True); print the load report (missing / unexpected keys must be
     empty). timm backbones are also re-checked independently: raw hub checkpoint -> the model's own filter ->
     key sets compared with the model, and every tensor compared with the loaded weights.
  2. pooled features (the tensor the head sees, before L2 norm) of `--n_train` stratified train and `--n_eval`
     stratified id_val images; kNN-1 (cosine) accuracy of id_val against train. Chance is 1/62 = 1.6%.
  3. CLIP-type backbones: zero-shot accuracy on the same id_val images with rft.fmow_prompts (Parthav's prompts);
     clip_vitl14 also checks that timm's image tower equals open_clip's encode_image.
  4. for each `--micro` (e.g. 32 16): `--steps` AdamW train steps (AMP only on CUDA); on CUDA OOM the same micro is
     retried with gradient checkpointing. Records img/s (median step after 2 warm-up steps), peak memory and an
     estimate of one 5-epoch full-train FT in GPU-hours (train + per-epoch id_val + final eval at the eval img/s).
  5. sha256 of the cached pretrained weight files (rft.models.weight_sha256).
Fails (exit 1, after all keys) on missing/unexpected keys, NaN/inf, kNN-1 below `--min_knn`, a tower mismatch, or
OOM at every micro. Writes --out (JSON, one record per key).
Kaggle Session 0 (rft.kaggle_stages): one process per GPU, then `--merge a.json b.json --out outputs/session0.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rft.data import FMoWDataset, build_transform, load_metadata, make_loader, stratified_subset  # noqa: E402
from rft.fmow_prompts import CLASSNAMES, FMOW_CATEGORIES, TEMPLATES  # noqa: E402
from rft.models import BACKBONES, backbone_spec, build_classifier, weight_sha256  # noqa: E402
from rft.utils import amp_dtype, autocast, get_device, sync  # noqa: E402


def smoke_transform(key: str, train: bool):
    """The pipeline's own transform at the backbone's input size (compact images are 224; Satlas resizes to 256)."""
    s = backbone_spec(key)
    return build_transform(s["mean"], s["std"], train=train, input_size=s["input_size"])


def _mem_reset(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps":
        torch.mps.empty_cache()


def _mem_gb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e9
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return float("nan")


def timm_key_check(key: str, model_backbone) -> dict:
    """Independent of timm.create_model's strict flag: raw checkpoint -> model's checkpoint_filter_fn ->
    compare key sets and tensors with the already-loaded backbone."""
    import importlib

    import timm
    from timm.models import load_state_dict_from_hf

    spec = BACKBONES[key]
    cfg = model_backbone.pretrained_cfg
    raw = load_state_dict_from_hf(cfg["hf_hub_id"], weights_only=True)
    fresh = timm.create_model(spec["timm_name"], pretrained=False, **spec["kwargs"])
    mod = importlib.import_module(type(fresh).__module__)
    sd = mod.checkpoint_filter_fn(raw, fresh) if hasattr(mod, "checkpoint_filter_fn") else raw
    want = set(fresh.state_dict())
    missing, unexpected = sorted(want - set(sd)), sorted(set(sd) - want)
    loaded = model_backbone.state_dict()
    mismatched = [k for k in want & set(sd) if not torch.equal(sd[k].to(loaded[k].dtype), loaded[k].cpu())]
    del raw, fresh, sd
    return dict(raw_missing=missing, raw_unexpected=unexpected, n_raw_keys=len(want), tensors_differ=mismatched)


@torch.no_grad()
def extract(backbone, ds, device, bs):
    backbone.eval()
    loader = make_loader(ds, bs, shuffle=False, num_workers=2, device=device)
    feats, ys = [], []
    t0 = time.time()
    for x, y, _ in loader:
        with autocast(device):
            feats.append(backbone(x.to(device)).float().cpu())
        ys.append(y)
    sync(device)
    dt = time.time() - t0
    return torch.cat(feats), torch.cat(ys), len(ds) / dt


def smoke_one(key, a, device, meta, data_dir) -> dict:
    rec = dict(key=key, errors=[])
    spec = backbone_spec(key)
    rec.update(input_size=spec["input_size"], mean=spec["mean"], std=spec["std"], family=spec["family"])
    print(f"\n=== {key}  family={spec['family']}  input={spec['input_size']}  mean={spec['mean']}  std={spec['std']}",
          flush=True)
    _mem_reset(device)
    t0 = time.time()
    model = build_classifier(key, 62, pretrained=True, feat_norm=True, grad_checkpointing=a.grad_ckpt)
    rep = getattr(model.backbone, "load_report", {})
    rec["load_report"] = {k: v for k, v in rep.items()}
    rec["load_s"] = round(time.time() - t0, 1)
    print(f"load ({rec['load_s']}s): source={rep.get('source')}")
    print(f"  missing keys    ({len(rep.get('missing', []))}): {rep.get('missing')}")
    print(f"  unexpected keys ({len(rep.get('unexpected', []))}): {rep.get('unexpected')}")
    for extra in ("n_loaded", "dropped_non_encoder", "dropped_prefixes", "pos_embed_check", "discarded"):
        if extra in rep:
            print(f"  {extra}: {rep[extra]}")
    if rep.get("unexpected") or [k for k in rep.get("missing", []) if k != "pos_embed"]:
        rec["errors"].append("missing/unexpected keys")
    if spec["family"] == "timm":
        kc = timm_key_check(key, model.backbone)
        rec["timm_key_check"] = kc
        print(f"  independent check vs raw checkpoint: missing={kc['raw_missing']} unexpected={kc['raw_unexpected']} "
              f"tensors_differ={len(kc['tensors_differ'])} of {kc['n_raw_keys']}")
        if kc["raw_missing"] or kc["raw_unexpected"] or kc["tensors_differ"]:
            rec["errors"].append("timm raw checkpoint key check failed")
    rec["feat_dim"] = model.feat_dim
    n_params = sum(p.numel() for p in model.backbone.parameters())
    rec["backbone_params_M"] = round(n_params / 1e6, 1)
    print(f"feat_dim={model.feat_dim}  backbone params={rec['backbone_params_M']}M")
    model.to(device)

    # ---- features + kNN-1 (pretrained weights, before any training step)
    tr_idx = stratified_subset(meta[meta.split == "train"], a.n_train, 0)
    ev_idx = stratified_subset(meta[meta.split == "id_val"], a.n_eval, 0)
    tf = smoke_transform(key, train=False)
    Xtr, ytr, _ = extract(model.backbone, FMoWDataset(data_dir, "train", tf, indices=tr_idx, meta=meta), device,
                          a.eval_bs)
    Xev, yev, eval_ips = extract(model.backbone, FMoWDataset(data_dir, "id_val", tf, indices=ev_idx, meta=meta),
                                 device, a.eval_bs)
    rec["eval_img_s"] = round(eval_ips, 1)
    if not (torch.isfinite(Xtr).all() and torch.isfinite(Xev).all()):
        rec["errors"].append("non-finite features")
    rec["feat_norm_mean"] = round(float(Xev.norm(dim=-1).mean()), 3)
    sim = F.normalize(Xev, dim=-1) @ F.normalize(Xtr, dim=-1).T
    knn = float((ytr[sim.argmax(1)] == yev).float().mean())
    rec["knn1"] = round(knn, 4)
    print(f"kNN-1 (cosine; {len(yev)} id_val vs {len(ytr)} train): {knn:.4f}   (chance {1 / 62:.4f})  "
          f"eval {eval_ips:.1f} img/s  |f| mean {rec['feat_norm_mean']}")
    if not knn >= a.min_knn:
        rec["errors"].append(f"kNN-1 {knn:.4f} < {a.min_knn}")

    # ---- zero-shot (CLIP-type)
    if spec["has_text_tower"]:
        from rft.zeroshot import build_zeroshot_head, load_clip_and_tokenizer

        clip, tok = load_clip_and_tokenizer(key, device)
        with tempfile.TemporaryDirectory() as td:
            p = build_zeroshot_head(key, CLASSNAMES, TEMPLATES, Path(td) / "zs.pt", device, model=clip, tokenizer=tok)
            head = torch.load(p, weights_only=False)
        W, scale = head["weight"], head["extra"]["logit_scale"]
        logits = F.normalize(Xev, dim=-1) @ W.T
        zs = float((logits.argmax(1) == yev).float().mean())
        rec["zeroshot"] = round(zs, 4)
        rec["logit_scale"] = round(scale, 3)
        print(f"zero-shot ({len(CLASSNAMES)} classes x {len(TEMPLATES)} templates, logit_scale={scale:.2f}): {zs:.4f}")
        if spec["family"] == "timm":  # timm image tower vs open_clip's own image tower
            ds = FMoWDataset(data_dir, "id_val", tf, indices=ev_idx[:8], meta=meta)
            x = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
            with torch.no_grad():
                a_ = model.backbone.eval()(x).float()
                b_ = clip.encode_image(x).float()
            cos = F.cosine_similarity(a_, b_, dim=-1)
            rel = float((a_ - b_).norm() / b_.norm())
            rec["tower_check"] = dict(min_cos=round(float(cos.min()), 6), rel_err=float(f"{rel:.2e}"))
            print(f"timm image tower vs open_clip encode_image: min cos {float(cos.min()):.6f}  rel err {rel:.2e}")
            if float(cos.min()) < 0.999:
                rec["errors"].append("timm/open_clip image tower mismatch")
        del clip, tok
        gc.collect()

    # ---- train steps at each micro-batch (OOM -> retry with grad checkpointing)
    split_n = meta.split.value_counts()
    rec["train"] = {}
    for micro in a.micro:
        tries = [True] if a.grad_ckpt else [False, True]
        for gc_on in tries:
            r = train_bench(model, key, a, device, meta, data_dir, tr_idx, micro, gc_on)
            rec["train"][str(micro)] = r
            if not r.get("oom"):
                break
        r = rec["train"][str(micro)]
        if r.get("oom"):
            print(f"train @ micro {micro}: OOM even with grad checkpointing")
            continue
        if r.get("non_finite"):
            rec["errors"].append(f"non-finite loss/grad at micro {micro}")
        # FT budget (matched recipe): 5 epochs of full train + id_val after every epoch + the 4 eval splits once
        evals = 5 * int(split_n.get("id_val", 0)) + sum(int(split_n.get(x, 0)) for x in ("id_val", "id_test", "val", "test"))
        r["est_ft_gpu_h"] = round((5 * int(split_n.get("train", 0)) / r["img_s"] + evals / eval_ips) / 3600, 2)
        print(f"train @ micro {micro}{' + grad ckpt' if r['grad_ckpt'] else ''}: {a.steps} steps, losses "
              f"{r['losses'][:3]}...{r['losses'][-1:]}  {r['img_s']} img/s (median after warm-up)  peak "
              f"{r['peak_mem_gb']} GB  -> est. 5-epoch FT {r['est_ft_gpu_h']} GPU-h", flush=True)
    ok = [r for r in rec["train"].values() if not r.get("oom")]
    if not ok:
        rec["errors"].append("OOM at every micro-batch")
    else:  # summary columns: the first micro that fit
        rec["train_img_s"], rec["peak_mem_gb"] = ok[0]["img_s"], ok[0]["peak_mem_gb"]
    try:
        rec["weights"] = weight_sha256(key)
        for label, f in rec["weights"].items():
            print(f"weights {label}: sha256 {f['sha256']}" + (f" (zip {f['zip_sha256']})" if f.get("zip_sha256") else ""))
    except Exception as e:  # logging only
        rec["weights"] = f"sha256 failed: {type(e).__name__}: {e}"
    del model
    gc.collect()
    _mem_reset(device)
    print(f"RESULT {key}: {'OK' if not rec['errors'] else 'FAIL ' + '; '.join(rec['errors'])}", flush=True)
    return rec


OOM_ERRORS = tuple({getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError), torch.cuda.OutOfMemoryError})


def train_bench(model, key, a, device, meta, data_dir, tr_idx, micro, grad_ckpt) -> dict:
    """`a.steps` AdamW steps at `micro` (AMP on CUDA); img/s = micro / median step time after 2 warm-up steps."""
    model.backbone.set_grad_checkpointing(grad_ckpt)
    model.train()
    _mem_reset(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype(device) == torch.float16 else None
    ds = FMoWDataset(data_dir, "train", smoke_transform(key, train=True), indices=tr_idx, meta=meta)
    loader = make_loader(ds, micro, shuffle=True, num_workers=2, device=device, drop_last=True)
    batches = iter(loader)
    step_s, losses, peak, non_finite = [], [], 0.0, False
    try:
        for _ in range(a.steps):
            try:
                x, y, _ = next(batches)
            except StopIteration:
                batches = iter(loader)
                x, y, _ = next(batches)
            x, y = x.to(device), y.to(device)
            sync(device)
            t = time.time()
            with autocast(device):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            else:
                loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sync(device)
            step_s.append(time.time() - t)
            losses.append(float(loss.detach()))
            peak = max(peak, _mem_gb(device))
            if not (math.isfinite(losses[-1]) and math.isfinite(float(gn))):
                non_finite = True
    except OOM_ERRORS:
        print(f"train @ micro {micro}{' + grad ckpt' if grad_ckpt else ''}: CUDA out of memory", flush=True)
        return dict(micro=micro, grad_ckpt=grad_ckpt, oom=True)
    finally:
        opt.zero_grad(set_to_none=True)
        del opt
        gc.collect()
        _mem_reset(device)
    timed = step_s[2:] if len(step_s) > 3 else step_s
    return dict(micro=micro, grad_ckpt=grad_ckpt, oom=False, img_s=round(micro / float(np.median(timed)), 1),
                peak_mem_gb=round(peak, 2), losses=[round(v, 4) for v in losses], non_finite=non_finite)


def print_summary(recs: dict, keys) -> None:
    print("\nkey                  dim  eval img/s   kNN-1  zero-shot  load  status   train: micro [+ckpt] img/s peakGB "
          "est.FT-GPU-h")
    for key in keys:
        r = recs[key]
        rep = r.get("load_report", {})
        zs = f"{r['zeroshot']:.4f}" if "zeroshot" in r else "-"
        tr = "  ".join(
            f"{m}{'+ckpt' if t.get('grad_ckpt') else ''}: " + ("OOM" if t.get("oom") else
                                                               f"{t['img_s']} {t['peak_mem_gb']} {t.get('est_ft_gpu_h')}")
            for m, t in r.get("train", {}).items())
        print(f"{key:20s} {r.get('feat_dim', '-'):>4} {r.get('eval_img_s', '-'):>11} {r.get('knn1', '-'):>7} {zs:>10}  "
              f"{len(rep.get('missing', []))}/{len(rep.get('unexpected', []))}   {'OK  ' if not r['errors'] else 'FAIL'}"
              f"     {tr}")


def merge(paths, out) -> dict:
    """Session 0 runs one smoke process per GPU; combine their JSON files into one and print the table."""
    recs = {}
    for p in paths:
        if Path(p).exists():
            recs.update(json.loads(Path(p).read_text()))
        else:
            print(f"!!! {p} missing (that process failed before writing)")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recs, indent=2, default=str))
    print(f"merged {len(recs)} backbones -> {out}")
    print_summary(recs, list(recs))
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keys", nargs="+")
    ap.add_argument("--data_dir")
    ap.add_argument("--device")
    ap.add_argument("--micro", type=int, nargs="+", default=[4], help="micro-batches to time, e.g. 32 16")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--grad_ckpt", action="store_true", help="always use grad checkpointing (else only after OOM)")
    ap.add_argument("--n_train", type=int, default=2048)
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--min_knn", type=float, default=0.05, help="fail below this kNN-1 accuracy (chance 0.016)")
    ap.add_argument("--out", default="outputs/smoke_backbones.json")
    ap.add_argument("--merge", nargs="+", help="only merge these smoke JSON files into --out and print the table")
    a = ap.parse_args(argv)
    if a.merge:
        recs = merge(a.merge, a.out)
        bad = [k for k, r in recs.items() if r.get("errors")]
        if bad or not recs:
            raise SystemExit(f"smoke FAILED for {bad or 'every backbone (no records)'}")
        return
    if not (a.keys and a.data_dir):
        ap.error("--keys and --data_dir are required (unless --merge)")
    device = get_device(a.device)
    data_dir = Path(a.data_dir).expanduser()
    classes = json.loads((data_dir / "classes.json").read_text())
    if classes != FMOW_CATEGORIES:
        raise SystemExit("classes.json order differs from rft.fmow_prompts.FMOW_CATEGORIES")
    meta = load_metadata(data_dir)
    print(f"device={device} amp={amp_dtype(device)} keys={a.keys} micro={a.micro}")
    out = Path(a.out)
    recs = json.loads(out.read_text()) if out.exists() else {}
    for key in a.keys:
        try:
            recs[key] = smoke_one(key, a, device, meta, data_dir)
        except Exception as e:  # keep going; report at the end
            import traceback

            traceback.print_exc()
            recs[key] = dict(key=key, errors=[f"{type(e).__name__}: {e}"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(recs, indent=2, default=str))
    print_summary(recs, a.keys)
    bad = [k for k in a.keys if recs[k]["errors"]]
    if bad:
        raise SystemExit(f"smoke FAILED for {bad}")


if __name__ == "__main__":
    main()
