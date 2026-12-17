"""WILDS FMoW leaderboard rows + our runs, in leaderboard format (OOD test worst-region acc, then OOD test avg;
mean (std) over seeds; % accuracy). Our numbers come from rft.wilds_eval (the official evaluator's semantics);
rft.satellite_report builds them from run outputs and writes leaderboard.csv / leaderboard.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SOURCE_URL = "https://wilds.stanford.edu/leaderboard/"
ACCESSED = "2026-12-15"
# Ranked by OOD test worst-region accuracy; mean (std) over 3 seeds. extra_data = the leaderboard's asterisk
# for extra pretraining data (all foundation-model entries).
WILDS_ROWS = [
    dict(entry="Latent Domain Modeling (w/ GeoCLIP)", model="CLIP ViT-L/14@336px + GeoCLIP location encoder",
         worst_region=55.7, worst_region_std=1.15, ood_avg=66.6, ood_avg_std=0.71, extra_data=True),
    dict(entry="AutoFT", model="CLIP ViT-L/14@336px", worst_region=51.8, worst_region_std=0.41, ood_avg=68.2,
         ood_avg_std=0.05, extra_data=True),
    dict(entry="SGD (Freeze-Embed)", model="CLIP ViT-L/14@336px", worst_region=50.3, worst_region_std=1.1,
         ood_avg=68.3, ood_avg_std=0.42, extra_data=True),
    dict(entry="Model Soups", model="CLIP ViT-L", worst_region=47.6, worst_region_std=0.33, ood_avg=69.5,
         ood_avg_std=0.08, extra_data=True),
    dict(entry="ERM", model="CLIP ViT-L", worst_region=46.1, worst_region_std=0.59, ood_avg=66.9, ood_avg_std=0.17,
         extra_data=True),
    dict(entry="ERM (grid search)", model="DenseNet121", worst_region=31.3, worst_region_std=0.17, ood_avg=52.7,
         ood_avg_std=0.23, extra_data=False),
]

# The two ViT-B backbones of the first round used a different recipe (spec: "old recipe").
OLD_RECIPE_BACKBONES = frozenset({"dinov2_vitb14", "clip_vitb16"})
BACKBONE_LABELS = {
    "dinov3_vitl16_web": "DINOv3 ViT-L/16 (web)", "dinov3_vitl16_sat": "DINOv3 ViT-L/16 (sat493m)",
    "satlas_swinv2b": "Satlas Swin-v2-B (NAIP)", "prithvi_eo2_300m": "Prithvi-EO-2.0 300M",
    "clip_vitl14": "CLIP ViT-L/14", "skyclip_vitl14": "SkyCLIP ViT-L/14",
    "remoteclip_vitl14": "RemoteCLIP ViT-L/14",
    "dinov2_vitb14": "DINOv2 ViT-B/14", "clip_vitb16": "CLIP ViT-B/16",
}
METHOD_LABELS = {"zeroshot": "Zero-shot", "lp": "LP", "lp_r512": "LP @512", "ft": "FT",
                 "ft_rwrc": "FT (region-class reweighted)", "ft_zs": "FT (zero-shot head)", "lpft": "LP-FT",
                 "wise": "WiSE-FT (LP start)", "wise_zs": "WiSE-FT (zero-shot start)"}
COLUMNS = ["rank", "entry", "model", "backbone", "method", "worst_region", "worst_region_std", "ood_avg",
           "ood_avg_std", "n_seeds", "extra_data", "source", "recipe"]


def wilds_table() -> pd.DataFrame:
    t = pd.DataFrame(WILDS_ROWS)
    t["n_seeds"] = 3
    t["source"] = "WILDS leaderboard"
    t["recipe"] = ""
    t["backbone"] = ""
    t["method"] = ""
    return t


def ours_table(ours: pd.DataFrame) -> pd.DataFrame:
    """ours: backbone, method, n_seeds, worst_region, worst_region_std, ood_avg, ood_avg_std (in %)[, alpha]."""
    t = ours.copy()
    label = t.method.map(lambda m: METHOD_LABELS.get(m, m))
    if "alpha" in t:
        label = [f"{lab}, α={a}" if isinstance(a, str) and a else lab for lab, a in zip(label, t.alpha)]
    t["entry"] = [f"{lab} (ours)" for lab in label]
    t["model"] = t.backbone.map(lambda b: BACKBONE_LABELS.get(b, b))
    t["extra_data"] = True  # every backbone we fine-tune is a pretrained foundation model
    t["source"] = "ours"
    t["recipe"] = np.where(t.backbone.isin(OLD_RECIPE_BACKBONES), "old recipe", "matched recipe")
    return t


def build(ours: pd.DataFrame) -> pd.DataFrame:
    b = pd.concat([wilds_table(), ours_table(ours)], ignore_index=True)
    b = b.sort_values(["worst_region", "ood_avg"], ascending=False, kind="stable").reset_index(drop=True)
    b["rank"] = np.arange(1, len(b) + 1)
    return b[COLUMNS]


def _fmt(m, s):
    """55.7 (1.15), 50.3 (1.1), 44.5 (0.8): std printed with the precision it was given/needs."""
    if pd.isna(m):
        return "–"
    if pd.isna(s):
        return f"{m:.1f}"
    sd = f"{s:.2f}".rstrip("0").rstrip(".") if s >= 0.1 else f"{s:.2f}"
    return f"{m:.1f} ({sd})"


def to_markdown(board: pd.DataFrame) -> str:
    L = [f"WILDS FMoW leaderboard ({SOURCE_URL}, accessed {ACCESSED}) with our runs. OOD test accuracy in %, "
         "mean (std) over seeds (single runs have no std). Ranked by worst-region accuracy (Other excluded). "
         "\\* = extra pretraining data (foundation models). Our numbers use the official WILDS evaluator "
         "(rft.wilds_eval); 'old recipe' marks the first-round ViT-B runs.", "",
         "| rank | entry | model | OOD worst region | OOD avg | seeds | source |", "|---|---|---|---|---|---|---|"]
    for r in board.itertuples():
        src = r.source + (f", {r.recipe}" if r.recipe else "")
        L.append(f"| {r.rank} | {r.entry}{'*' if r.extra_data else ''} | {r.model} | "
                 f"{_fmt(r.worst_region, r.worst_region_std)} | {_fmt(r.ood_avg, r.ood_avg_std)} | {r.n_seeds} | {src} |")
    return "\n".join(L) + "\n"
