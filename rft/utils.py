"""Device, AMP, seeding, config and IO helpers shared by every stage."""
from __future__ import annotations

import contextlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def get_device(name: str | None = None) -> torch.device:
    """cuda > mps > cpu, unless `name` (or $RFT_DEVICE) forces one."""
    name = name or os.environ.get("RFT_DEVICE")
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device: torch.device) -> torch.dtype | None:
    """AMP only on CUDA: bf16 on Ampere+, fp16 (with a GradScaler) on T4/P100."""
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def autocast(device: torch.device):
    dt = amp_dtype(device)
    if dt is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dt)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_num_workers(device: torch.device) -> int:
    n = os.cpu_count() or 2
    if device.type == "cpu":
        return 0
    return min(8, max(2, n - 1))  # Colab has 2 vCPUs: still use 2 decode workers


def atomic_torch_save(obj, path: str | Path) -> None:
    """Write to a temp file then rename, so a killed session never leaves a torn checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def load_yaml(path: str | Path | None) -> dict:
    if not path:
        return {}
    return yaml.safe_load(Path(path).read_text()) or {}


def resolve_data_dir(data_dir: str | None) -> Path:
    d = data_dir or os.environ.get("RFT_DATA") or str(Path.home() / "data/fmow/compact")
    return Path(d).expanduser()
