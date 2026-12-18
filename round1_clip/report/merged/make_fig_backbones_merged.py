#!/usr/bin/env python3
"""Rebuild figs/fig_backbones.pdf with the Prithvi rows filled in. Same plotting code and style as
fig_backbones() in make_assets.py, but it reads the numbers from gen/tab_round2.tex (Arjun's generated table,
with Parthav's Prithvi rows from report/make_merge_assets.py) instead of the Kaggle result files.
Prithvi's FT point is the fixed random-head run (logits x100); it uses the Round-1 pipeline (see Table 2).
The ERM line is the WILDS leaderboard ERM CLIP-L entry from gen/tab_leaderboard.tex (66.9 / 46.1).
Usage (from report/merged): python make_fig_backbones_merged.py"""
import math, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID_C = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
    "axes.linewidth": 0.8, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
METHOD_STYLE = {"zeroshot": ("Zero-shot", "#8a8a8a", "v"), "lp": ("LP (frozen)", C_BLUE, "o"),
                "ft": ("FT", C_ORANGE, "s"), "ft_zs": ("FT, zero-shot head", C_YELLOW, "D"), "lpft": ("LP-FT", C_AQUA, "^")}
LABEL2M = {"LP": "lp", "FT": "ft", "FT, logits $\\times$100": "ft", "FT (zero-shot head)": "ft_zs",
           "LP-FT": "lpft", "Zero-shot": "zeroshot"}
ORDER = [("DINOv3-L/16", "web"), ("DINOv3-L/16", "SAT-493M"), ("Satlas Swin-v2-B", "NAIP"),
         ("Prithvi-EO-2.0-100M", "HLS"), ("CLIP-L/14", "web"), ("SkyCLIP-L/14", "SkyScript"), ("RemoteCLIP-L/14", "RS data")]
ERM_OOD, ERM_WR = 66.9, 46.1

R, cur = {}, None
for line in (HERE / "gen" / "tab_round2.tex").read_text(encoding="utf-8").splitlines():
    if "&" not in line or line.startswith("Backbone"): continue
    cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
    if cells[0]:
        m = re.match(r"(.+?) \((.+?)\)", cells[0].replace("$^\\ddagger$", ""))
        cur = (m.group(1), m.group(2))
    meth = LABEL2M.get(cells[1])
    if meth is None: continue
    num = lambda s: float(re.match(r"[\d.]+", s).group(0))
    R[(cur, meth)] = {"ood": num(cells[3]), "wr": num(cells[4])}
assert all(any(k[0] == bb for k in R) for bb in ORDER), sorted({k[0] for k in R})

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
ys = {bb: len(ORDER) - 1 - i for i, bb in enumerate(ORDER)}
g = lambda bb, m, k: R.get((bb, m), {}).get(k)
for ax, key, title, ref in ((axes[0], "ood", "OOD test, average accuracy (%)", ERM_OOD),
                            (axes[1], "wr", "OOD test, worst-region accuracy (%)", ERM_WR)):
    ax.axvline(ref, color=INK2, lw=0.8, zorder=1)
    ax.text(ref, len(ORDER) - 0.35, "WILDS ERM\nCLIP-L", fontsize=6.5, color=INK2, ha="center", va="bottom")
    for bb in ORDER:
        y = ys[bb]
        have = [(m, g(bb, m, key)) for m in METHOD_STYLE if g(bb, m, key) is not None]
        xs = [v for _, v in have]
        ax.plot([min(xs), max(xs)], [y, y], color="#d0d0d0", lw=1.0, zorder=2)
        for m, v in have:
            lab, c, mk = METHOD_STYLE[m]
            dy = {"ft": 0.14, "lpft": -0.14}.get(m, 0.0)
            ax.scatter([v], [y + dy], s=30, marker=mk, color=c, edgecolors="white", linewidths=0.8, zorder=3)
    ax.set_xlabel(title)
    ax.grid(axis="y", visible=False)
    vals = [g(bb, m, key) for bb in ORDER for m in METHOD_STYLE if g(bb, m, key) is not None] + [ref]
    ax.set_xlim(math.floor(min(vals) / 5) * 5 - 1, math.ceil(max(vals) / 5) * 5 + 1)
    ax.set_ylim(-0.6, len(ORDER) + 0.2)
axes[0].set_yticks([ys[bb] for bb in ORDER])
DAG = r"$^\ddagger$"
axes[0].set_yticklabels([n + (DAG if "Prithvi" in n else "") + "\n(" + t + ")" for n, t in ORDER], fontsize=7.2)
from matplotlib.lines import Line2D
hs = [Line2D([], [], ls="", marker=mk, color=c, markeredgecolor="white", ms=6, label=lab)
      for m, (lab, c, mk) in METHOD_STYLE.items()]
fig.legend(handles=hs, loc="upper center", ncol=5, bbox_to_anchor=(0.56, 1.07), frameon=False)
fig.tight_layout()
fig.savefig(HERE / "figs" / "fig_backbones.pdf")
fig.savefig(HERE / "figs" / "fig_backbones_preview.png", dpi=200)
print("wrote figs/fig_backbones.pdf;", len(R), "points")
