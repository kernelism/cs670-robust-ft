#!/usr/bin/env python3
"""Numbers + figures for the IEEE paper that are not already produced by make_report_assets.py (CLIP) and
make_prithvi_assets.py (Prithvi): the SkyCLIP backbone, and the cross-backbone figures.
Reads only per-example predictions (out*/preds/*.npz) and the shared cache metadata.
DINOv2 numbers are quoted from Arjun's results (dinov2-results.html) and marked as quoted.
Usage (project root): python report/make_paper_assets.py"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "clip_fmow"))
import clip_fmow as C
C.CACHE_DIR = os.path.join(ROOT, "out", "cache")
OUT = os.path.join(ROOT, "report", "paper"); FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
SPL = ["id_val", "id_test", "val", "test"]
meta = {s: np.load(C.cache_paths(os.path.join(ROOT, "out"), s)[1], allow_pickle=True) for s in SPL}
RN = list(meta["test"]["region_names"]); CN = C.class_names()
AFR = RN.index("Africa"); SUR = CN.index("single-unit residential"); POW = CN.index("place of worship")


def load(d):
    return {os.path.basename(f)[:-4]: dict(np.load(f)) for f in glob.glob(os.path.join(ROOT, d, "preds", "*.npz"))}


RUNS = {"clip": load("out"), "skyclip": load("out_skyclip"), "remoteclip": load("out_remoteclip"),
        "prithvi": load("out_prithvi"), "clip_b32": load("out_clip_b32")}   # clip_b32: partial control (LP + seed-0 FT only)
corr = lambda bb, r, s: RUNS[bb][r][s].astype(int) == meta[s]["y"]
wr = lambda c: C.worst_region(c, meta["test"]["region"], RN)[0]


def seeds(bb, fam, al=None):
    rr = RUNS[bb]
    names = [f"{fam}_s{s}" + (f"_a{al:.2f}" if al is not None else "") for s in range(3)]
    return [n for n in names if n in rr] or ([fam] if fam in rr else [])


def m(bb, fam, fn, al=None):
    v = [fn(r) for r in seeds(bb, fam, al)]
    return 100 * float(np.mean(v)), (100 * float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


def summary(bb, fam, al=None):
    return {k: m(bb, fam, fn, al) for k, fn in {
        "id_test": lambda r: corr(bb, r, "id_test").mean(), "ood_test": lambda r: corr(bb, r, "test").mean(),
        "worst_region": lambda r: wr(corr(bb, r, "test")), "id_val": lambda r: corr(bb, r, "id_val").mean(),
        "ood_val": lambda r: corr(bb, r, "val").mean()}.items()}


def africa(bb, fam, al=None):
    """Single-unit residential in Africa vs elsewhere (OOD test) and the share sent to place of worship."""
    y, reg = meta["test"]["y"], meta["test"]["region"]
    a = (y == SUR) & (reg == AFR); o = (y == SUR) & (reg != AFR); out = []
    for r in seeds(bb, fam, al):
        p = RUNS[bb][r]["test"].astype(int)
        out.append([(p[a] == SUR).mean(), (p[o] == SUR).mean(), (p[a] == POW).mean()])
    v = 100 * np.mean(out, 0)
    return {"sur_africa": v[0], "sur_elsewhere": v[1], "sur_africa_to_pow": v[2], "n_africa": int(a.sum())}


def region_drop(bb, fam, region):
    i = RN.index(region); v = []
    for r in seeds(bb, fam):
        ci, co = corr(bb, r, "id_test"), corr(bb, r, "test")
        v.append([ci[meta["id_test"]["region"] == i].mean(), co[meta["test"]["region"] == i].mean()])
    return list(100 * np.mean(v, 0))


ALPHAS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]


def wise_name(bb, start, al):
    if al == 0.0: return {"zs": "zeroshot", "lp": "linprobe"}[start]
    if al == 1.0: return {"zs": "ft_zs", "lp": "lpft" if bb != "prithvi" else "lpft_lr1e-04"}[start]
    return f"wise_{start}" + ("_lr1e-04" if bb == "prithvi" else "")


def wise_path(bb, start):
    rows = []
    for al in ALPHAS:
        fam = wise_name(bb, start, al); a_ = al if fam.startswith("wise") else None
        rows.append({"alpha": al, **{k: v[0] for k, v in summary(bb, fam, a_).items()}})
    return rows


num = {}
# ---- SkyCLIP main table
sky = {"zeroshot": summary("skyclip", "zeroshot"), "linprobe": summary("skyclip", "linprobe"),
       "ft_zs": summary("skyclip", "ft_zs"), "ft_rand": summary("skyclip", "ft_rand"), "lpft": summary("skyclip", "lpft")}
paths = {(bb, st): wise_path(bb, st) for bb, st in [("clip", "zs"), ("clip", "lp"), ("skyclip", "zs"), ("skyclip", "lp"),
                                                   ("remoteclip", "zs"), ("remoteclip", "lp"), ("prithvi", "lp")]}
pick = {}
for k, p in paths.items():
    pick[k] = {"id_val": max(p, key=lambda r: r["id_val"])["alpha"], "ood_val": max(p, key=lambda r: r["ood_val"])["alpha"]}
for st in ["zs", "lp"]:
    al = pick[("skyclip", st)]["id_val"]
    sky[f"wise_{st}_idval"] = summary("skyclip", f"wise_{st}", al) if 0 < al < 1 else sky["ft_zs" if st == "zs" else "lpft"]
    sky[f"wise_{st}_idval"]["alpha"] = al
num["skyclip"] = sky
rc = {f: summary("remoteclip", f) for f in ["zeroshot", "linprobe", "ft_zs", "ft_rand", "lpft"]}
for st in ["zs", "lp"]:
    al = pick[("remoteclip", st)]["id_val"]
    rc[f"wise_{st}_idval"] = summary("remoteclip", f"wise_{st}", al) if 0 < al < 1 else rc["ft_zs" if st == "zs" else "lpft"]
    rc[f"wise_{st}_idval"]["alpha"] = al
num["remoteclip"] = rc
num["clip_b32_partial"] = {f: summary("clip_b32", f) for f in ["linprobe", "ft_zs"]}
num["remoteclip_africa"] = {f: africa("remoteclip", f) for f in ["zeroshot", "linprobe", "ft_zs", "lpft"]}
num["remoteclip_region_drop"] = {r: region_drop("remoteclip", "ft_zs", r) for r in ["Africa", "Europe"]}
num["clip_region_drop"] = {r: region_drop("clip", "ft_zs", r) for r in ["Africa", "Europe"]}
num["wise_alpha_pick"] = {f"{bb}_{st}": v for (bb, st), v in pick.items()}
num["wise_paths"] = {f"{bb}_{st}": v for (bb, st), v in paths.items()}
num["skyclip_africa"] = {f: africa("skyclip", f) for f in ["zeroshot", "linprobe", "ft_zs", "lpft"]}
num["skyclip_africa"]["wise_zs_a0.80"] = africa("skyclip", "wise_zs", 0.8)
num["skyclip_region_drop"] = {r: region_drop("skyclip", "ft_zs", r) for r in ["Africa", "Europe", "Americas", "Asia", "Oceania"]}
num["clip_africa"] = {f: africa("clip", f) for f in ["zeroshot", "linprobe", "ft_zs", "lpft"]}
json.dump(num, open(os.path.join(OUT, "paper_numbers.json"), "w"), indent=1, default=float)

# ---- figures (same style as the CLIP / Prithvi figures)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4,
                     "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})
# fixed categorical order: blue, orange, green, yellow (same as the earlier figures + SkyCLIP 4th)
BB = {"clip": ("CLIP ViT-B/16", "#257de0", "o"), "dino": ("DINOv2 ViT-B/14", "#f47230", "s"),
      "prithvi": ("Prithvi-EO-2.0", "#00b894", "^"), "skyclip": ("SkyCLIP ViT-B/32", "#f2a600", "D"),
      "remoteclip": ("RemoteCLIP ViT-B/32", "#ee7fac", "v")}

# (1) WiSE paths: OOD test and worst region vs alpha
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
for (bb, st), p in paths.items():
    name, col, mk = BB[bb]; ls = "-" if st == "zs" else "--"
    lab = f"{name}, {'zero-shot' if st == 'zs' else 'LP'} start"
    ax[0].plot(ALPHAS, [r["ood_test"] for r in p], color=col, ls=ls, marker=mk, label=lab, mfc=col if st == "zs" else "white")
    ax[1].plot(ALPHAS, [r["worst_region"] for r in p], color=col, ls=ls, marker=mk, mfc=col if st == "zs" else "white")
    a_ = pick[(bb, st)]["id_val"]; r = p[ALPHAS.index(a_)]
    for j, k in enumerate(["ood_test", "worst_region"]):
        ax[j].plot(a_, r[k], marker="*", ms=10, color=col, mec="#191919", mew=0.6, ls="none", zorder=5)
ax[0].set_xlabel("mixing coefficient α"); ax[0].set_ylabel("OOD test accuracy (%)"); ax[0].set_title("(a) OOD test", fontsize=8)
ax[1].set_xlabel("mixing coefficient α"); ax[1].set_ylabel("OOD worst-region accuracy (%)"); ax[1].set_title("(b) OOD worst region", fontsize=8)
h, l = ax[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], marker="*", ms=9, color="#999999", mec="#191919", ls="none")); l.append("α chosen on ID val")
fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.17, 1, 1)); plt.savefig(os.path.join(FIG, "wise_paths.pdf")); plt.savefig(os.path.join(FIG, "wise_paths.png")); plt.close()

# (2) backbones: LP / FT / LP-FT / WiSE (ID-val alpha) for each metric
D = {"dino": {"Linear probe": (45.2, 40.0, 24.9), "FT": (70.3, 64.4, 44.5), "LP-FT": (69.0, 61.6, 41.3), "WiSE-FT": (69.1, 61.7, 41.5)}}
g = lambda s: (s["id_test"][0], s["ood_test"][0], s["worst_region"][0])
clip_wise = summary("clip", "wise_lp", 0.8)          # CLIP: ID val picks 0.8 (LP start) and 1.0 (= FT, ZS start)
D["clip"] = {"Linear probe": g(summary("clip", "linprobe")), "FT": g(summary("clip", "ft_zs")),
             "LP-FT": g(summary("clip", "lpft")), "WiSE-FT": g(summary("clip", "ft_zs"))}
D["skyclip"] = {"Linear probe": g(sky["linprobe"]), "FT": g(sky["ft_zs"]), "LP-FT": g(sky["lpft"]), "WiSE-FT": g(sky["wise_zs_idval"])}
D["remoteclip"] = {"Linear probe": g(rc["linprobe"]), "FT": g(rc["ft_zs"]), "LP-FT": g(rc["lpft"]), "WiSE-FT": g(rc["ft_zs"])}
D["prithvi"] = {"Linear probe": g(summary("prithvi", "linprobe")), "FT": g(summary("prithvi", "ft_rand_lr1e-04_ls100")),
                "LP-FT": g(summary("prithvi", "lpft_lr1e-04")), "WiSE-FT": g(summary("prithvi", "lpft_lr1e-04"))}
num["backbones_fig"] = D
json.dump(num, open(os.path.join(OUT, "paper_numbers.json"), "w"), indent=1, default=float)
meths = ["Linear probe", "FT", "LP-FT", "WiSE-FT"]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
for j, title in enumerate(["ID test", "OOD test", "OOD worst region"]):
    for i, mt in enumerate(meths):
        for k, bb in enumerate(["clip", "dino", "skyclip", "remoteclip", "prithvi"]):
            name, col, mk = BB[bb]
            ax[j].plot(D[bb][mt][j], i + (k - 2) * 0.12, marker=mk, color=col, ms=5.5, ls="none", mec="white", mew=0.6)
    ax[j].set_title(title, fontsize=8); ax[j].set_xlabel("accuracy (%)")
ax[0].set_yticks(range(len(meths))); ax[0].set_yticklabels(meths); ax[0].invert_yaxis()
hs = [plt.Line2D([], [], marker=BB[b][2], color=BB[b][1], ls="none", label=BB[b][0] + (" (quoted)" if b == "dino" else ""))
      for b in ["clip", "dino", "skyclip", "remoteclip", "prithvi"]]
fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(os.path.join(FIG, "backbones.pdf")); plt.savefig(os.path.join(FIG, "backbones.png")); plt.close()

print(json.dumps({k: num[k] for k in ["remoteclip_africa", "remoteclip_region_drop", "clip_region_drop", "wise_alpha_pick", "clip_b32_partial"]}, indent=1, default=float))
for k, v in rc.items():
    print("RC", k, {kk: (round(vv[0], 1), None if vv[1] is None else round(vv[1], 1)) for kk, vv in v.items() if kk != "alpha"}, v.get("alpha", ""))
for k, v in sky.items():
    print(k, {kk: (round(vv[0], 1), None if vv[1] is None else round(vv[1], 1)) for kk, vv in v.items() if kk != "alpha"}, v.get("alpha", ""))
