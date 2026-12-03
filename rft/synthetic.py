"""Tiny synthetic dataset in the exact PLAN.md data contract (tests and smoke runs).

Each class gets its own colour, plus noise, so a linear probe and a fine-tune can
actually learn it. Regions use WILDS-style names including "Other".
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SPLITS = ("train", "id_val", "id_test", "val", "test")
REGION_NAMES = ["Asia", "Europe", "Africa", "Americas", "Oceania", "Other"]


def make_synthetic_contract(
    root: str | Path,
    n_classes: int = 4,
    sizes: dict | None = None,
    image_size: int = 224,
    seed: int = 0,
) -> Path:
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    sizes = sizes or {"train": 48, "id_val": 16, "id_test": 16, "val": 16, "test": 24}
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 256, size=(n_classes, 3))
    classes = [f"class_{c}" for c in range(n_classes)]

    rows = []
    idx = 0
    for split in SPLITS:
        n = sizes[split]
        ys = np.arange(n) % n_classes  # every class in every split
        rng.shuffle(ys)
        # ID splits are early years, OOD splits later years (mimics FMoW-WILDS)
        years = rng.integers(2002, 2013, n) if split in ("train", "id_val", "id_test") else rng.integers(2013, 2018, n)
        regions = rng.integers(0, len(REGION_NAMES), n)
        regions[: len(REGION_NAMES)] = np.arange(len(REGION_NAMES))  # all regions present, incl. Other
        with zipfile.ZipFile(root / "images" / f"{split}.zip", "w", compression=zipfile.ZIP_STORED) as zf:
            for k in range(n):
                y = int(ys[k])
                base = np.broadcast_to(palette[y], (image_size, image_size, 3)).astype(np.float32)
                noise = rng.normal(0, 40, size=(image_size, image_size, 3))
                arr = np.clip(base + noise, 0, 255).astype(np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr, "RGB").save(buf, format="JPEG", quality=95)
                zf.writestr(f"{idx}.jpg", buf.getvalue())
                rows.append(
                    dict(
                        idx=idx,
                        split=split,
                        y=y,
                        category=classes[y],
                        region=int(regions[k]),
                        region_name=REGION_NAMES[int(regions[k])],
                        year=int(years[k]),
                    )
                )
                idx += 1
    meta = pd.DataFrame(rows)
    meta.to_parquet(root / "metadata.parquet", index=False)
    (root / "classes.json").write_text(json.dumps(classes))
    (root / "README.md").write_text("Synthetic FMoW-contract fixture for tests.\n")
    return root
