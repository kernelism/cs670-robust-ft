"""Throughput (img/s) and memory per backbone on synthetic 224x224 images (no data loading).

  python scripts/benchmark.py                                  # both backbones, auto device
  python scripts/benchmark.py --backbones dinov2_vitb14 --train_batch 32 64 --grad_checkpointing both

Train step = forward + backward + AdamW step at the given micro-batch (AMP on CUDA only).
Memory: CUDA peak allocated (exact); MPS driver-allocated after the step (approximate).
Writes outputs/benchmark_<device>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rft.models import build_classifier  # noqa: E402
from rft.utils import amp_dtype, autocast, get_device, sync  # noqa: E402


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


def bench_infer(model, device, batch, steps, warmup):
    model.eval()
    x = torch.randn(batch, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            with autocast(device):
                model(x)
        sync(device)
        t = time.time()
        for _ in range(steps):
            with autocast(device):
                model(x)
        sync(device)
    return batch * steps / (time.time() - t)


def bench_train(model, device, batch, steps, warmup):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype(device) == torch.float16)
    x = torch.randn(batch, 3, 224, 224, device=device)
    y = torch.randint(0, 62, (batch,), device=device)
    _mem_reset(device)

    def step():
        with autocast(device):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        return loss

    for _ in range(warmup):
        loss = step()
    sync(device)
    t = time.time()
    for _ in range(steps):
        loss = step()
    sync(device)
    rate = batch * steps / (time.time() - t)
    mem = _mem_gb(device)
    assert torch.isfinite(loss).item()
    del opt
    return rate, mem


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbones", nargs="+", default=["dinov2_vitb14", "clip_vitb16"])
    ap.add_argument("--train_batch", type=int, nargs="+", default=[32])
    ap.add_argument("--infer_batch", type=int, default=64)
    ap.add_argument("--grad_checkpointing", choices=["off", "on", "both"], default="both")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--device")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args(argv)
    device = get_device(a.device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    print(f"device={device} ({name}) amp={amp_dtype(device)} torch={torch.__version__}")
    ckpts = {"off": [False], "on": [True], "both": [False, True]}[a.grad_checkpointing]
    results = []
    for bb in a.backbones:
        model = build_classifier(bb, 62, pretrained=True).to(device)
        r = dict(backbone=bb, device=str(device), device_name=name,
                 infer_img_s=round(bench_infer(model, device, a.infer_batch, a.steps, a.warmup), 1),
                 infer_batch=a.infer_batch)
        print(f"{bb}: inference {r['infer_img_s']} img/s (batch {a.infer_batch})", flush=True)
        for gc in ckpts:
            model.backbone.set_grad_checkpointing(gc)
            for b in a.train_batch:
                try:
                    rate, mem = bench_train(model, device, b, a.steps, a.warmup)
                    print(f"{bb}: train {rate:.1f} img/s, mem {mem:.2f} GB (micro {b}, ckpt={gc})", flush=True)
                    results.append(dict(r, train_batch=b, grad_checkpointing=gc, train_img_s=round(rate, 1),
                                        mem_gb=round(mem, 2)))
                except RuntimeError as e:  # OOM
                    print(f"{bb}: micro {b} ckpt={gc} failed: {str(e)[:120]}", flush=True)
                    results.append(dict(r, train_batch=b, grad_checkpointing=gc, error=str(e)[:200]))
                    _mem_reset(device)
        del model
        _mem_reset(device)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    p = Path(a.out) / f"benchmark_{device.type}.json"
    p.write_text(json.dumps(results, indent=2))
    print(f"-> {p}")


if __name__ == "__main__":
    main()
