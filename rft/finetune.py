"""Full fine-tuning (FT) and LP-FT.

  FT:    python -m rft.finetune --config configs/dinov2_vitb14.yaml --method ft   --lr 3e-5 --seed 0
  LP-FT: python -m rft.finetune --config configs/dinov2_vitb14.yaml --method lpft --lr 1e-5 --seed 0 \
             --init_head outputs/lp_dinov2_vitb14/head.pt

AdamW, linear warmup + cosine decay (per optimizer step), grad clipping, gradient accumulation
to a fixed --effective_batch whatever the micro --batch_size. id_val accuracy after every epoch
selects the checkpoint (best.pt); final.pt is the last epoch. last.pt holds the full training
state and is rewritten (atomically) every epoch, so rerunning the same command resumes.
--deadline (absolute unix time) and --max_hours (from this session's start) stop the run cleanly before
an epoch that would end after them; run.json then says status=incomplete with the stop_reason.
After training, best.pt (keep=best) or final.pt (keep=last) is evaluated on --eval_splits ->
outputs/<run>/preds_<split>.parquet.

Recipe switches (config keys / flags; the defaults are the old DINOv2/CLIP-B recipe):
  aug: flip|rrc          train aug (rft.data.build_transform); input size and norm come from backbone_spec
  feat_norm: bool        L2-normalise features before the head; an --init_head must then have been fit with
                         feat_norm (refused otherwise)
  ft_feat_norm: bool     feat_norm for a random-head FT (--method ft) instead; lpft / ft_zs keep feat_norm. The new
                         backbones' configs set feat_norm: true, ft_feat_norm: false (at lr 3e-5 a random head on
                         unit-norm features barely moves: DINOv3 FT loss stayed near ln 62). An explicit
                         --feat_norm / --no-feat_norm wins over both (resolve_feat_norm). A run whose feat_norm was
                         turned off this way (config feat_norm on, ft, effective off) is named ..._nfn
  keep: best|last        best: id_val-best epoch (best.pt); last: the final epoch (final.pt; no best.pt written)
  loss_weights: none|region_class
                         per-example CE weight = inverse train frequency of its (region, class) cell, scaled to
                         mean 1 over training examples and capped at 10 (region_class_weights)
All four, like warmup_steps (an explicit value is used as given), are part of the run identity.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import AUGS, EVAL_SPLITS, FMoWDataset, build_transform, load_metadata, make_loader, stratified_subset
from .evaluate import predict, predict_logits
from .models import apply_lora, backbone_spec, build_classifier, head_hash, load_head, merged_state_dict
from .utils import (amp_dtype, atomic_torch_save, autocast, default_num_workers, get_device, load_yaml,
                    resolve_data_dir, seed_everything, write_json)

DEFAULTS = dict(
    method="ft",            # ft (random head) | lpft (LP head) | ft_zs (zero-shot head); see resolve_cfg
    lr=3e-5,                # WiSE-FT App. D.2 default for CLIP ViT-B/16 end-to-end FT
    weight_decay=0.1,       # WiSE-FT App. D.2
    epochs=10,              # WiSE-FT App. D.2 (budget may force fewer; see BUDGET.md)
    effective_batch=128,    # LP-FT paper App. B (ImageNet / CLIP ViT-B/16 runs)
    batch_size=32,          # micro-batch; accumulation = effective_batch / batch_size
    warmup_steps=None,      # None -> min(500, 10% of total steps); 500 is the WiSE-FT default
    grad_clip=1.0,          # WiSE-FT App. D.2
    seed=0,
    train_subset=None,
    subset_seed=0,          # fixed across methods/seeds so every run sees the same subset
    init_head=None,
    aug="flip",             # flip (old recipe) | rrc (RandomResizedCrop scale 0.5-1 + flip, matched recipe)
    feat_norm=False,        # L2-normalise features before the head
    ft_feat_norm=None,      # feat_norm for --method ft (random head); None -> feat_norm
    keep="best",            # best (id_val-selected epoch) | last (final epoch)
    loss_weights="none",    # none | region_class
    grad_checkpointing=False,
    lora_rank=None,
    lora_alpha=None,
    num_classes=62,
    eval_splits=list(EVAL_SPLITS),
    eval_batch_size=None,
    num_workers=None,
    max_hours=None,         # hours from this session's start
    deadline=None,          # absolute unix time; rft.sweep passes one shared deadline to all its jobs
    stop_after_epochs=None,
    keep_epoch_ckpts=False,
    keep_last=False,        # last.pt (weights + AdamW state, ~1 GB) is deleted once the run is done
    out_dir="outputs",
    ckpt_dir="checkpoints",
    data_dir=None,
    device=None,
    log_every=50,
)


def make_lr_lambda(warmup: int, total: int):
    warmup = max(0, int(warmup))

    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return f


FINAL_EVAL_FALLBACK_S = 15 * 60   # final 4-split eval + final.pt save when no id_val eval has been timed yet
FINAL_SAVE_MARGIN_S = 120


def final_eval_seconds(history: list, n_eval: int, n_id_val: int) -> float:
    """Time the last epoch must leave for the final eval on every eval split (+ final.pt save): the last epoch's
    id_val eval rate x the eval images, +25 % and a save margin; FINAL_EVAL_FALLBACK_S without a timed eval."""
    t = history[-1].get("eval_seconds") if history else None
    if not t or not n_id_val:
        return float(FINAL_EVAL_FALLBACK_S)
    return 1.25 * n_eval * float(t) / n_id_val + FINAL_SAVE_MARGIN_S


def deadline_reached(now: float, deadline: float | None, history: list, final_eval_s: float = 0.0) -> bool:
    """True if the next epoch should not start: the deadline has passed, or 1.1x the mean of the last
    (up to) 3 epochs (+ final_eval_s, the final eval + save, when the next epoch is the last) would overrun it.
    With no epoch timed yet, only a passed deadline (or the final eval alone) stops."""
    if deadline is None:
        return False
    if now >= deadline:
        return True
    per_epoch = float(np.mean([h["seconds"] for h in history[-3:]])) if history else 0.0
    if not history and not final_eval_s:
        return False
    return now + 1.1 * per_epoch + final_eval_s > deadline


KEEPS = ("best", "last")
LOSS_WEIGHTS = ("none", "region_class")
LOSS_WEIGHT_CLIP = 10.0
# Recipe keys added for the matched recipe. A run.json / last.pt written before they existed ran with
# these values, so a missing key compares equal to its default.
RECIPE_DEFAULTS = dict(aug="flip", feat_norm=False, keep="best", loss_weights="none")


def region_class_weights(train_meta, clip: float = LOSS_WEIGHT_CLIP):
    """Per-example loss weights: 1 / (train count of the example's (region, class) cell), scaled so the
    mean over training examples is 1 with every weight capped at `clip` (the scale s solves
    mean(min(s / count, clip)) = 1, so the cap holds exactly after normalising).
    Returns (pd.Series of weights indexed by idx, in train_meta's order; info dict)."""
    import pandas as pd

    df = train_meta[["idx", "region", "y"]].reset_index(drop=True)
    count = df.groupby(["region", "y"])["idx"].transform("count").to_numpy(np.float64)
    inv = 1.0 / count
    if clip < 1.0:
        raise ValueError("clip must be >= 1 (the mean weight)")

    def mean_w(scale):
        return np.minimum(scale * inv, clip).mean()

    lo, hi = 1.0 / inv.mean(), clip / inv.min()   # mean_w(lo) <= 1 <= mean_w(hi) = clip
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mean_w(mid) < 1.0 else (lo, mid)
    w = np.minimum(hi * inv, clip)
    w = np.minimum(w / w.mean(), clip)
    cells = (df.assign(count=count.astype(int), weight=w).groupby(["region", "y"], as_index=False)
             .agg(count=("count", "first"), weight=("weight", "first")))
    info = dict(min=float(w.min()), max=float(w.max()), mean=float(w.mean()), clip=float(clip),
                n_cells=int(len(cells)), n_clipped_cells=int((cells.weight >= clip - 1e-9).sum()),
                frac_examples_clipped=float((w >= clip - 1e-9).mean()), cells=cells)
    return pd.Series(w, index=df.idx.to_numpy(), name="weight"), info


def setup_model(cfg: dict):
    """Pretrained backbone + head. LP-FT: head from the LP head file. FT: random head (seeded).
    feat_norm=True normalises features before the head; a loaded head file's own feat_norm then applies."""
    torch.manual_seed(int(cfg.get("seed", 0)))
    model = build_classifier(cfg["backbone"], int(cfg.get("num_classes", 62)),
                             grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
                             feat_norm=bool(cfg.get("feat_norm", False)))
    if cfg.get("init_head"):
        load_head(model, cfg["init_head"])
    if cfg.get("lora_rank"):
        apply_lora(model, int(cfg["lora_rank"]), alpha=cfg.get("lora_alpha"))
    return model


def resolve_feat_norm(method: str, cfg: dict, cli=None) -> bool:
    """Effective feat_norm of a finetune run: an explicit CLI value wins; a random-head FT uses the config's
    ft_feat_norm when it is set; otherwise the config's feat_norm."""
    if cli is not None:
        return bool(cli)
    if method == "ft" and cfg.get("ft_feat_norm") is not None:
        return bool(cfg["ft_feat_norm"])
    return bool(cfg.get("feat_norm", False))


def nfn_suffix(method: str, config_feat_norm, feat_norm) -> str:
    """'_nfn' for a random-head FT run without feat_norm while its config turns feat_norm on (the new backbones),
    so it never shares a name with the feat_norm-on FT runs of the first satellite session."""
    return "_nfn" if method == "ft" and bool(config_feat_norm) and not bool(feat_norm) else ""


def default_run_name(cfg):
    """cfg: method, backbone, lr, seed[, train_subset, lora_rank, loss_weights, feat_norm (effective),
    config_feat_norm (the config's feat_norm)]. Suffix order: _n<subset> _lora<r> _nfn _rwrc."""
    name = f"{cfg['method']}_{cfg['backbone']}_lr{cfg['lr']:g}_s{cfg['seed']}"
    if cfg.get("train_subset"):
        name += f"_n{cfg['train_subset']}"
    if cfg.get("lora_rank"):
        name += f"_lora{cfg['lora_rank']}"
    name += nfn_suffix(cfg["method"], cfg.get("config_feat_norm"), cfg.get("feat_norm"))
    if cfg.get("loss_weights") == "region_class":
        name += "_rwrc"
    return name


def _weights_obj(model, cfg, epoch, extra=None):
    return dict(model=merged_state_dict(model), backbone=cfg["backbone"], num_classes=cfg["num_classes"],
                feat_norm=model.feat_norm, epoch=epoch, method=cfg["method"], lr=cfg["lr"], seed=cfg["seed"],
                train_subset=cfg.get("train_subset"), lora_rank=cfg.get("lora_rank"),
                aug=cfg.get("aug", "flip"), keep=cfg.get("keep", "best"),
                loss_weights=cfg.get("loss_weights", "none"),
                init_head=cfg.get("init_head"), init_head_hash=cfg.get("init_head_hash"), **(extra or {}))


# Keys that define a run. A rerun under the same run name must match them (operational keys such as
# batch_size, grad_checkpointing, num_workers, paths and max_hours may change between sessions).
IDENTITY_KEYS = ("backbone", "method", "lr", "weight_decay", "epochs", "effective_batch", "warmup_steps",
                 "grad_clip", "seed", "train_subset", "subset_seed", "init_head_hash", "lora_rank", "lora_alpha",
                 "num_classes", "aug", "feat_norm", "keep", "loss_weights")


def count_steps(n_train: int, batch_size: int, effective_batch: int, epochs: int) -> tuple[int, int]:
    """(optimizer steps per epoch, total steps); drop_last micro-batches, `accum` of them per step."""
    accum = effective_batch // batch_size
    steps_per_epoch = (n_train // batch_size) // accum
    return steps_per_epoch, steps_per_epoch * epochs


def resolve_warmup(warmup_steps, total_steps: int):
    """None -> min(500, 10% of total steps); an explicit value is kept as is."""
    return warmup_steps if warmup_steps is not None else min(500, int(0.1 * total_steps))


def _resolved_identity(cfg: dict, n_train) -> dict:
    """cfg's identity keys with train-time defaults resolved as train() does (warmup_steps=None -> its
    value for n_train), so an auto value matches the resolved one that run.json records."""
    out = {k: cfg.get(k) for k in IDENTITY_KEYS}
    for k, default in RECIPE_DEFAULTS.items():
        out[k] = default if out[k] is None else out[k]
    out["feat_norm"] = bool(out["feat_norm"])
    need = ("batch_size", "effective_batch", "epochs")
    if out["warmup_steps"] is None and n_train is not None and all(cfg.get(k) for k in need):
        _, total = count_steps(int(n_train), *(int(cfg[k]) for k in need))
        out["warmup_steps"] = resolve_warmup(None, total)
    return out


def config_mismatch(saved: dict, requested: dict, n_train=None) -> list[str]:
    """Identity keys that differ. With n_train (the training-set size), auto values are resolved first."""
    def norm(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    s, r = _resolved_identity(saved, n_train), _resolved_identity(requested, n_train)
    return [k for k in IDENTITY_KEYS if norm(s[k]) != norm(r[k])]


def _refuse_if_stale(saved: dict, cfg: dict, what: str, where: Path, n_train=None):
    diff = config_mismatch(saved, cfg, n_train)
    if diff:
        s, r = _resolved_identity(saved, n_train), _resolved_identity(cfg, n_train)

        def show(raw, res, k):
            return f"{res[k]!r}" if raw.get(k) == res[k] else f"{raw.get(k)!r} (auto -> {res[k]!r})"
        detail = ", ".join(f"{k}: saved={show(saved, s, k)} requested={show(cfg, r, k)}" for k in diff)
        raise SystemExit(f"refusing to {what}: {where} was made with a different config ({detail}). "
                         f"Use another --run name or delete it.")


def train(cfg: dict) -> dict:
    device = get_device(cfg.get("device"))
    data_dir = resolve_data_dir(cfg.get("data_dir"))
    run = cfg.get("run") or default_run_name(cfg)
    run_dir, ck_dir = Path(cfg["out_dir"]) / run, Path(cfg["ckpt_dir"]) / run
    ck_dir.mkdir(parents=True, exist_ok=True)
    if cfg["effective_batch"] % cfg["batch_size"] != 0:
        raise SystemExit(f"effective_batch {cfg['effective_batch']} must be a multiple of batch_size {cfg['batch_size']}")
    accum = cfg["effective_batch"] // cfg["batch_size"]

    if (ck_dir / "final.pt").exists() and all((run_dir / f"preds_{s}.parquet").exists() for s in cfg["eval_splits"]):
        saved = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
        _refuse_if_stale(saved, cfg, "treat this run as done", run_dir / "run.json", n_train=saved.get("n_train"))
        print(f"[{run}] already done; skipping (delete {ck_dir} to retrain)")
        return dict(status="done", run=run)

    meta = load_metadata(data_dir)
    train_meta = meta[meta.split == "train"]
    keep = stratified_subset(train_meta, cfg["train_subset"], cfg["subset_seed"]) if cfg.get("train_subset") else None
    spec = backbone_spec(cfg["backbone"])
    mean, std, input_size = spec["mean"], spec["std"], int(spec["input_size"])
    aug = cfg.get("aug", "flip")
    eval_tf = build_transform(mean, std, train=False, input_size=input_size)
    train_ds = FMoWDataset(data_dir, "train", build_transform(mean, std, train=True, input_size=input_size, aug=aug),
                           indices=keep, meta=meta)
    val_ds = FMoWDataset(data_dir, "id_val", eval_tf, meta=meta)
    keep_rule = cfg.get("keep", "best")
    lw_info, lw_table = {}, None
    if cfg.get("loss_weights", "none") == "region_class":
        w, wi = region_class_weights(train_ds.meta)
        lw_table = torch.zeros(int(train_ds.meta.idx.max()) + 1, dtype=torch.float32)
        lw_table[torch.tensor(w.index.to_numpy(), dtype=torch.long)] = torch.tensor(w.to_numpy(), dtype=torch.float32)
        lw_info = dict(loss_weight_min=wi["min"], loss_weight_max=wi["max"], loss_weight_clip=wi["clip"],
                       loss_weight_n_cells=wi["n_cells"], loss_weight_n_clipped_cells=wi["n_clipped_cells"],
                       loss_weight_frac_examples_clipped=wi["frac_examples_clipped"])
        run_dir.mkdir(parents=True, exist_ok=True)
        wi["cells"].to_csv(run_dir / "loss_weights.csv", index=False)
        print(f"[{run}] loss weights region_class: {wi['n_cells']} cells, min {wi['min']:.3g} max {wi['max']:.3g} "
              f"({wi['n_clipped_cells']} cells capped at {wi['clip']:g})", flush=True)
    nw = default_num_workers(device) if cfg.get("num_workers") is None else int(cfg["num_workers"])
    eval_bs = cfg.get("eval_batch_size") or 2 * cfg["batch_size"]
    steps_per_epoch, total_steps = count_steps(len(train_ds), cfg["batch_size"], cfg["effective_batch"], cfg["epochs"])
    if steps_per_epoch == 0:
        raise SystemExit("train set smaller than one effective batch")
    warmup = resolve_warmup(cfg.get("warmup_steps"), total_steps)

    model = setup_model(cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(warmup, total_steps))
    dt = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)

    state = dict(epoch=0, step=0, best_acc=-1.0, best_epoch=None, history=[])
    if (ck_dir / "last.pt").exists():
        ck = torch.load(ck_dir / "last.pt", map_location="cpu", weights_only=False)
        _refuse_if_stale(ck.get("cfg", {}), cfg, "resume", ck_dir / "last.pt", n_train=len(train_ds))
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"[{run}] resumed after epoch {state['epoch']} (best id_val {state['best_acc']:.4f})")

    info = dict(cfg, run=run, accum_steps=accum, steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                warmup_steps=warmup, n_train=len(train_ds), device=str(device), amp=str(dt),
                trainable_params=sum(p.numel() for p in params), input_size=input_size, norm_mean=list(mean),
                norm_std=list(std), model_feat_norm=bool(model.feat_norm),
                eval_ckpt="final.pt" if keep_rule == "last" else "best.pt", **lw_info)
    print(f"[{run}] device={device} amp={dt} n_train={len(train_ds)} micro={cfg['batch_size']} x accum={accum} "
          f"steps/epoch={steps_per_epoch} total={total_steps} warmup={warmup} aug={aug} input={input_size} "
          f"feat_norm={model.feat_norm} keep={keep_rule} loss_weights={cfg.get('loss_weights', 'none')}", flush=True)

    t_session = time.time()
    limits = []
    if cfg.get("deadline"):
        limits.append((float(cfg["deadline"]), "deadline"))
    if cfg.get("max_hours"):
        limits.append((t_session + float(cfg["max_hours"]) * 3600, "max_hours"))
    deadline, limit_name = min(limits) if limits else (None, None)
    epochs_this_session = 0
    status, stop_reason = "done", None
    n_eval = int(meta.split.isin(list(cfg["eval_splits"])).sum())
    for epoch in range(state["epoch"] + 1, cfg["epochs"] + 1):
        final_s = final_eval_seconds(state["history"], n_eval, len(val_ds)) if epoch == cfg["epochs"] else 0.0
        if deadline_reached(time.time(), deadline, state["history"], final_s):
            status, stop_reason = "incomplete", limit_name
            print(f"[{run}] stopping before epoch {epoch}: it would end after the {limit_name} "
                  + (f"with the final eval + save (~{final_s / 60:.0f} min) " if final_s else "")
                  + f"({time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(deadline))}); rerun to resume from last.pt",
                  flush=True)
            break
        if cfg.get("stop_after_epochs") and epochs_this_session >= cfg["stop_after_epochs"]:
            status, stop_reason = "incomplete", "stop_after_epochs"
            break
        t0 = time.time()
        epoch_seed = int(cfg["seed"]) * 10007 + epoch  # same shuffle + flips on resume
        torch.manual_seed(epoch_seed)
        loader = make_loader(train_ds, cfg["batch_size"], shuffle=True, num_workers=nw, device=device,
                             seed=epoch_seed, drop_last=True)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss, n_seen = 0.0, 0
        for i, (x, y, idx) in enumerate(loader):
            if i >= steps_per_epoch * accum:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(device):
                if lw_table is None:
                    loss = F.cross_entropy(model(x), y)
                else:   # mean over the micro-batch of w_i * CE_i (weights have mean 1 over the train set)
                    w_i = lw_table[idx].to(device, non_blocking=True)
                    loss = (w_i * F.cross_entropy(model(x), y, reduction="none")).mean()
            scaler.scale(loss / accum).backward()
            run_loss += loss.item() * len(y)
            n_seen += len(y)
            if (i + 1) % accum == 0:
                if cfg["grad_clip"]:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                state["step"] += 1
                if state["step"] % cfg["log_every"] == 0:
                    rate = n_seen / (time.time() - t0)
                    print(f"  ep{epoch} step {state['step']}/{total_steps} loss {run_loss / n_seen:.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {rate:.0f} img/s", flush=True)
        val_loader = make_loader(val_ds, eval_bs, shuffle=False, num_workers=nw, device=device)
        t_eval = time.time()
        logits, yv, _ = predict_logits(model, val_loader, device, desc="id_val")
        acc = float((logits.argmax(1) == yv).mean())
        secs = time.time() - t0
        state["history"].append(dict(epoch=epoch, train_loss=run_loss / max(1, n_seen), id_val_acc=acc,
                                     seconds=round(secs, 1), eval_seconds=round(time.time() - t_eval, 2),
                                     lr_end=sched.get_last_lr()[0]))
        state["epoch"] = epoch
        print(f"[{run}] epoch {epoch}/{cfg['epochs']} loss {run_loss / max(1, n_seen):.4f} "
              f"id_val {acc:.4f} ({secs / 60:.1f} min)", flush=True)
        if acc > state["best_acc"]:
            state["best_acc"], state["best_epoch"] = acc, epoch
            if keep_rule == "best":   # keep=last writes no best.pt, so nothing downstream can pick it up
                atomic_torch_save(_weights_obj(model, cfg, epoch, dict(id_val_acc=acc)), ck_dir / "best.pt")
        if cfg.get("keep_epoch_ckpts"):
            atomic_torch_save(_weights_obj(model, cfg, epoch, dict(id_val_acc=acc)), ck_dir / f"epoch{epoch:03d}.pt")
        atomic_torch_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                               scaler=scaler.state_dict(), state=state, cfg=cfg), ck_dir / "last.pt")
        epochs_this_session += 1
        write_json(dict(info, status="running", **state), run_dir / "run.json")

    if status == "done" and state["epoch"] >= cfg["epochs"]:
        last_acc = state["history"][-1]["id_val_acc"] if state["history"] else None
        atomic_torch_save(_weights_obj(model, cfg, state["epoch"], dict(id_val_acc=last_acc)), ck_dir / "final.pt")
        eval_name, eval_epoch = ("final.pt", state["epoch"]) if keep_rule == "last" else ("best.pt", state["best_epoch"])
        ev = torch.load(ck_dir / eval_name, map_location="cpu", weights_only=False)
        eval_model = build_classifier(cfg["backbone"], cfg["num_classes"], pretrained=False)
        eval_model.load_state_dict(ev["model"])
        eval_model.feat_norm = ev["feat_norm"]
        info.update(eval_ckpt=eval_name, eval_epoch=eval_epoch)
        print(f"[{run}] evaluating {eval_name} (epoch {eval_epoch}, keep={keep_rule}) on {cfg['eval_splits']}",
              flush=True)
        predict(eval_model, data_dir, run_dir, cfg["eval_splits"], eval_tf, device, eval_bs, nw, meta=meta)
        if not cfg.get("keep_last") and (ck_dir / "last.pt").exists():
            (ck_dir / "last.pt").unlink()
    else:
        status = "incomplete"
    write_json(dict(info, status=status, stop_reason=stop_reason, **state), run_dir / "run.json")
    return dict(status=status, stop_reason=stop_reason, run=run, **state)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML with defaults (CLI flags override)")
    ap.add_argument("--backbone")
    ap.add_argument("--run")
    ap.add_argument("--method", choices=["ft", "lpft", "ft_zs"],
                    help="ft: random head; lpft: --init_head is an LP head; ft_zs: --init_head is a zero-shot head")
    ap.add_argument("--init_head")
    ap.add_argument("--aug", choices=list(AUGS), help="flip (default) | rrc (RandomResizedCrop 0.5-1 + flip)")
    ap.add_argument("--feat_norm", action=argparse.BooleanOptionalAction, default=None,
                    help="L2-normalise features before the head")
    ap.add_argument("--keep", choices=list(KEEPS), help="best (id_val-selected epoch, default) | last (final epoch)")
    ap.add_argument("--loss_weights", choices=list(LOSS_WEIGHTS),
                    help="none (default) | region_class (inverse (region, class) frequency, capped at 10x)")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight_decay", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int, help="micro-batch per forward/backward")
    ap.add_argument("--effective_batch", type=int, help="examples per optimizer step (fixed)")
    ap.add_argument("--warmup_steps", type=int)
    ap.add_argument("--grad_clip", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--train_subset", type=int)
    ap.add_argument("--subset_seed", type=int)
    ap.add_argument("--grad_checkpointing", action="store_true", default=None)
    ap.add_argument("--lora_rank", type=int)
    ap.add_argument("--lora_alpha", type=float)
    ap.add_argument("--num_classes", type=int)
    ap.add_argument("--eval_splits", nargs="+")
    ap.add_argument("--eval_batch_size", type=int)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--max_hours", type=float,
                    help="hours from this session's start; stop cleanly (resumable) before an epoch that would overrun")
    ap.add_argument("--deadline", type=float,
                    help="absolute unix time; stop cleanly (resumable) before an epoch that would end after it")
    ap.add_argument("--stop_after_epochs", type=int, help="end this session after k epochs (testing resume)")
    ap.add_argument("--keep_epoch_ckpts", action="store_true", default=None)
    ap.add_argument("--keep_last", action="store_true", default=None, help="keep last.pt after the run is done")
    ap.add_argument("--out_dir")
    ap.add_argument("--ckpt_dir")
    ap.add_argument("--data_dir")
    ap.add_argument("--device")
    ap.add_argument("--log_every", type=int)
    return ap


def resolve_cfg(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    cfg = dict(DEFAULTS)
    y = load_yaml(a.config)
    y = {k: v for k, v in y.items() if k in DEFAULTS or k in ("backbone", "run")}
    cfg.update(y)
    cfg.update({k: v for k, v in vars(a).items() if v is not None and k != "config"})
    if not cfg.get("backbone"):
        raise SystemExit("--backbone (or config backbone:) is required")
    method_given = a.method is not None or "method" in y
    if cfg.get("init_head") and not method_given:
        raise SystemExit("--init_head needs an explicit --method (lpft for an LP head, ft_zs for a zero-shot head)")
    if cfg["method"] == "ft" and cfg.get("init_head"):
        raise SystemExit("--method ft trains a random head; use --method lpft or ft_zs with --init_head")
    if cfg["method"] in ("lpft", "ft_zs") and not cfg.get("init_head"):
        raise SystemExit(f"--method {cfg['method']} needs --init_head <head.pt>")
    for k in ("lr", "weight_decay"):
        cfg[k] = float(cfg[k])
    for k, allowed in (("aug", AUGS), ("keep", KEEPS), ("loss_weights", LOSS_WEIGHTS)):
        if cfg[k] not in allowed:
            raise SystemExit(f"{k}: {cfg[k]!r} is not one of {allowed}")
    for k in ("feat_norm", "ft_feat_norm"):
        v = y.get(k, DEFAULTS[k])
        if not isinstance(v, bool) and not (k == "ft_feat_norm" and v is None):
            raise SystemExit(f"{k} must be true or false, got {v!r}")
    cfg["config_feat_norm"] = y.get("feat_norm", DEFAULTS["feat_norm"])   # names the run (default_run_name: _nfn)
    cfg["feat_norm"] = resolve_feat_norm(cfg["method"], dict(cfg, feat_norm=cfg["config_feat_norm"]), a.feat_norm)
    if cfg["feat_norm"] and cfg.get("init_head"):
        head = torch.load(cfg["init_head"], map_location="cpu", weights_only=False)
        if not head.get("feat_norm", False):
            raise SystemExit(f"feat_norm is on but --init_head {cfg['init_head']} was fit without feat_norm; refit it "
                             f"on L2-normalised features (python -m rft.linear_probe --solver lbfgs)")
    cfg["init_head_hash"] = head_hash(cfg["init_head"]) if cfg.get("init_head") else None
    return cfg


def main(argv=None):
    cfg = resolve_cfg(argv)
    seed_everything(int(cfg["seed"]))
    return train(cfg)


if __name__ == "__main__":
    main()
