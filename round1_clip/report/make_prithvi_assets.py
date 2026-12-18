#!/usr/bin/env python3
"""Report numbers + figures for the third backbone, Prithvi-EO-2.0-100M-TL. Reads ONLY out_prithvi/preds/*.npz,
the shared cache metadata and (for the cross-backbone table) report/main_table.csv from the CLIP half.
DINOv2 numbers are quoted from Arjun's results (dinov2-results.html), marked source=quoted.
Usage: python report/make_prithvi_assets.py --out out_prithvi --cache out/cache --data data --report report"""
import argparse, glob, json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--out", default="out_prithvi"); p.add_argument("--cache", default="out/cache")
p.add_argument("--data", default="data"); p.add_argument("--report", default="report")
p.add_argument("--clip_out", default="out")
a = p.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "clip_fmow"))
import clip_fmow as C
C.CACHE_DIR = a.cache

R = os.path.join(a.report, "prithvi"); FIG = os.path.join(R, "figures"); os.makedirs(FIG, exist_ok=True)
SPL = ["id_val", "id_test", "val", "test"]
meta = {s: np.load(C.cache_paths(a.out, s)[1], allow_pickle=True) for s in SPL}
RN = list(meta["test"]["region_names"]); CN = C.class_names()
def load_runs(d): return {os.path.basename(f)[:-4]: dict(np.load(f)) for f in glob.glob(os.path.join(d, "preds", "*.npz"))}
runs, clip_runs = load_runs(a.out), load_runs(a.clip_out)
corr = lambda rr, r, s: rr[r][s].astype(int) == meta[s]["y"]
SEEDS = sorted({int(m.group(1)) for r in runs for m in [re.fullmatch(r"(?:lpft|ft_rand).*_s(\d)", r)] if m})
# chosen-lr run names (tuned runs keep an _lr suffix unless lr = 3e-5)
lrc = json.load(open(os.path.join(a.out, "lr_chosen.json"))) if os.path.exists(os.path.join(a.out, "lr_chosen.json")) else {}
def fam_name(m):
    lr = lrc.get(m, "3e-05"); return m if lr == "3e-05" else f"{m}_lr{lr}"
WISE = "wise_lp" + fam_name("lpft")[4:]
ALPHAS = sorted({float(r.rsplit("_a", 1)[1]) for r in runs if r.startswith(WISE + "_s0_a")})
wr = lambda c: C.worst_region(c, meta["test"]["region"], RN)
wy = lambda c: min(v[0] for v in C.group_acc(c, meta["test"]["year"]).values())

def seed_runs(fam, al=None, rr=runs):
    if fam == "linprobe": return ["linprobe"]
    if fam.startswith("wise"): return [f"{fam}_s{s}_a{al:.2f}" for s in SEEDS if f"{fam}_s{s}_a{al:.2f}" in rr]
    return [f"{fam}_s{s}" for s in SEEDS if f"{fam}_s{s}" in rr]

def stats(rs, fn):
    v = np.array([fn(r) for r in rs]) * 100
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))

# ---- WiSE alpha: ID val (headline) and OOD val (reported separately, never used for the headline)
idv = {al: np.mean([corr(runs, r, "id_val").mean() for r in seed_runs(WISE, al)]) for al in ALPHAS}
oov = {al: np.mean([corr(runs, r, "val").mean() for r in seed_runs(WISE, al)]) for al in ALPHAS}
pick = {"id_val": max(idv, key=idv.get), "ood_val": max(oov, key=oov.get)} if ALPHAS else {}

# ---- main table
rows = []
FT_LS = fam_name("ft_rand") + "_ls100"     # random-head FT with fixed logit scale 100 (follow-up, same lr as ft_rand)
entries = [("linprobe", "linprobe", None, ""), ("ft_rand", fam_name("ft_rand"), None, ""),
           ("ft_rand_ls100", FT_LS, None, ""), ("lpft", fam_name("lpft"), None, "")]
if pick: entries += [("wise_lp", WISE, pick["id_val"], "ID val"), ("wise_lp", WISE, pick["ood_val"], "OOD val")]
for meth, fam, al, crit in entries:
    rs = seed_runs(fam, al)
    if not rs: continue
    row = {"method": meth, "family": fam, "alpha": al, "alpha_chosen_on": crit, "n_seeds": len(rs)}
    for k, fn in {"id_test": lambda r: corr(runs, r, "id_test").mean(), "ood_test": lambda r: corr(runs, r, "test").mean(),
                  "ood_worst_region": lambda r: wr(corr(runs, r, "test"))[0], "ood_worst_year": lambda r: wy(corr(runs, r, "test")),
                  "id_val": lambda r: corr(runs, r, "id_val").mean(), "ood_val": lambda r: corr(runs, r, "val").mean()}.items():
        row[k], row[k + "_std"] = stats(rs, fn)
    c0 = corr(runs, rs[0], "test")
    (lo, hi), (wlo, whi) = C.bootstrap_ci(c0, meta["test"]["region"], RN, n=1000, seed=0)
    row.update({"worst_region_name": wr(c0)[1], "ood_ci_lo": 100 * lo, "ood_ci_hi": 100 * hi, "wr_ci_lo": 100 * wlo, "wr_ci_hi": 100 * whi})
    rows.append(row)
main = pd.DataFrame(rows); main.to_csv(os.path.join(R, "main_table_prithvi.csv"), index=False)

# ---- lr grid (seed 0)
g = []
for r in runs:
    m = re.fullmatch(r"(lpft|ft_rand)(?:_lr([0-9e.-]+))?_s0", r)
    if m:
        g.append({"method": m.group(1), "lr": float(m.group(2) or 3e-5), "id_val": 100 * corr(runs, r, "id_val").mean(),
                  "id_test": 100 * corr(runs, r, "id_test").mean(), "ood_test": 100 * corr(runs, r, "test").mean(),
                  "ood_worst_region": 100 * wr(corr(runs, r, "test"))[0]})
gd = pd.DataFrame(g).sort_values(["method", "lr"]) if g else pd.DataFrame()
if len(gd):
    gd["chosen"] = gd.groupby("method")["id_val"].transform("max") == gd["id_val"]
    gd.to_csv(os.path.join(R, "lr_grid_prithvi_seed0.csv"), index=False)

# chosen-lr run names (the tuned runs keep a suffix unless lr = 3e-5)
# ---- region ID vs OOD, and the Africa single-unit-residential diagnosis
y, rgn = meta["test"]["y"], meta["test"]["region"]
af = RN.index("Africa"); k_sur = CN.index("single-unit residential"); k_pow = CN.index("place of worship")
HEAD = [("linprobe", None), (fam_name("ft_rand"), None), (FT_LS, None), (fam_name("lpft"), None)]
if pick: HEAD.append((WISE, pick["id_val"]))
rg_rows, sur_rows = [], []
for fam, al in HEAD:
    rs = seed_runs(fam, al)
    if not rs: continue
    for s in ["id_test", "test"]:
        for ri, name in enumerate(RN):
            m = meta[s]["region"] == ri
            if name == "Other" or m.sum() == 0: continue
            accs = [corr(runs, r, s)[m].mean() for r in rs]
            rg_rows.append({"family": fam, "alpha": al, "split": s, "region": name, "n": int(m.sum()),
                            "acc": 100 * np.mean(accs), "std": 100 * np.std(accs, ddof=1) if len(accs) > 1 else np.nan})
    v = {"sur_acc_africa": [], "sur_acc_elsewhere": [], "sur_to_pow_africa": []}
    for r in rs:
        pr = runs[r]["test"].astype(int); ma, mo = (y == k_sur) & (rgn == af), (y == k_sur) & (rgn != af)
        v["sur_acc_africa"].append((pr[ma] == k_sur).mean()); v["sur_acc_elsewhere"].append((pr[mo] == k_sur).mean())
        v["sur_to_pow_africa"].append((pr[ma] == k_pow).mean())
    sur_rows.append({"family": fam, "alpha": al, **{k: 100 * np.mean(x) for k, x in v.items()}})
pd.DataFrame(rg_rows).to_csv(os.path.join(R, "by_region_prithvi.csv"), index=False)
pd.DataFrame(sur_rows).to_csv(os.path.join(R, "africa_diagnosis_prithvi.csv"), index=False)

# ---- three backbones (CLIP recomputed from its preds via report/main_table.csv; DINOv2 quoted)
cm = pd.read_csv(os.path.join(a.report, "main_table.csv"))
def clip_row(fam, crit=""):
    d = cm[(cm.family == fam) & ((cm.alpha_chosen_on.fillna("") == crit))]
    if len(d): return d.iloc[0]
    rs = [r for r in clip_runs if re.fullmatch(fam + r"_s\d", r)]          # e.g. ft_rand_ls100 (not in main_table)
    if not rs: return pd.Series({"id_test": None, "ood_test": None, "ood_worst_region": None, "n_seeds": 0})
    return pd.Series({"id_test": stats(rs, lambda r: corr(clip_runs, r, "id_test").mean())[0],
                      "ood_test": stats(rs, lambda r: corr(clip_runs, r, "test").mean())[0],
                      "ood_worst_region": stats(rs, lambda r: wr(corr(clip_runs, r, "test"))[0])[0], "n_seeds": len(rs)})
def prow(fam, crit=""):
    d = main[(main.method == fam) & (main.alpha_chosen_on == crit)]; return d.iloc[0] if len(d) else None
tri = []
for label, cf, cc, pf, pc, dino in [
        ("Linear probe", "linprobe", "", "linprobe", "", (45.2, 40.0, 24.9)),
        ("FT (random head)", "ft_rand", "", "ft_rand", "", (70.3, 64.4, 44.5)),   # DINOv2 "FT" = random head
        ("FT, zero-shot head (CLIP only)", "ft_zs", "", None, "", (None, None, None)),
        ("FT, random head, logit scale 100 (CLIP: seed 0 only)", "ft_rand_ls100", "", "ft_rand_ls100", "", (None, None, None)),
        ("LP-FT", "lpft", "", "lpft", "", (69.0, 61.6, 41.3)),
        ("WiSE-FT, LP start (α on ID val)", "wise_lp", "ID val", "wise_lp", "ID val", (69.1, 61.7, 41.5))]:
    c, q = clip_row(cf, cc), prow(pf, pc)
    for bb, src, (i, o, w) in [("CLIP ViT-B/16", "computed", (c.id_test, c.ood_test, c.ood_worst_region)),
                               ("DINOv2 ViT-B/14", "quoted", dino),
                               ("Prithvi-EO-2.0-100M", "computed", (q.id_test, q.ood_test, q.ood_worst_region) if q is not None else (None,) * 3)]:
        ns = {"CLIP ViT-B/16": c.get("n_seeds", None), "Prithvi-EO-2.0-100M": q.n_seeds if q is not None else None}.get(bb, 3 if i is not None else None)
        tri.append({"method": label, "backbone": bb, "id_test": i, "ood_test": o, "ood_worst_region": w, "n_seeds": ns, "source": src})
tri = pd.DataFrame(tri); tri.to_csv(os.path.join(R, "three_backbones.csv"), index=False)

# ---- figures (validated reference palette, categorical slots 1-3 in fixed order; marker = 2nd encoding)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 5,
                     "legend.frameon": False, "savefig.dpi": 300})
BB = {"CLIP ViT-B/16": ("#257de0", "o"), "DINOv2 ViT-B/14": ("#f47230", "s"), "Prithvi-EO-2.0-100M": ("#00b894", "^")}

# (1) WiSE-FT from the LP start, CLIP vs Prithvi (DINOv2 preds are not in this repo)
if pick:
    clip_al = sorted({float(r.rsplit("_a", 1)[1]) for r in clip_runs if r.startswith("wise_lp_s0_a")})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for bb, rr, als in [("CLIP ViT-B/16", clip_runs, clip_al), ("Prithvi-EO-2.0-100M", runs, ALPHAS)]:
        col, mk = BB[bb]; xs, ys, ws = [], [], []
        for al in als:
            wn = WISE if rr is runs else "wise_lp"
            rs = [f"{wn}_s{s}_a{al:.2f}" for s in range(3) if f"{wn}_s{s}_a{al:.2f}" in rr]
            xs.append(stats(rs, lambda r: corr(rr, r, "id_test").mean())[0])
            ys.append(stats(rs, lambda r: corr(rr, r, "test").mean())[0])
            ws.append(stats(rs, lambda r: wr(corr(rr, r, "test"))[0])[0])
        ax[0].plot(als, ys, color=col, marker=mk, label=bb); ax[1].plot(als, ws, color=col, marker=mk, label=bb)
    ax[0].set_xlabel("mixing coefficient α (0 = linear probe, 1 = LP-FT)"); ax[0].set_ylabel("OOD test accuracy (%)")
    ax[1].set_xlabel("mixing coefficient α"); ax[1].set_ylabel("OOD worst-region acc. (%)")
    ax[0].set_title("(a) OOD test vs α", fontsize=8); ax[1].set_title("(b) worst region vs α", fontsize=8)
    ax[0].legend(fontsize=7, loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "wise_lp_clip_vs_prithvi.png")); plt.savefig(os.path.join(FIG, "wise_lp_clip_vs_prithvi.pdf")); plt.close()

# (2) three backbones: ID vs OOD vs worst region for each method (dot plot, one panel per metric)
t = tri.dropna(subset=["ood_test"])
meths = [m for m in tri.method.unique() if m in set(t.method)]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
for j, (k, title) in enumerate([("id_test", "ID test"), ("ood_test", "OOD test"), ("ood_worst_region", "OOD worst region")]):
    for i, m in enumerate(meths):
        for bb, (col, mk) in BB.items():
            d = t[(t.method == m) & (t.backbone == bb)]
            if len(d) and pd.notna(d[k].iloc[0]):
                ax[j].plot(d[k].iloc[0], i, marker=mk, color=col, ms=6, ls="none", mec="white", mew=0.8)
    ax[j].set_title(title, fontsize=8); ax[j].set_xlabel("accuracy (%)")
ax[0].set_yticks(range(len(meths))); ax[0].set_yticklabels(meths); ax[0].invert_yaxis()
hs = [plt.Line2D([], [], marker=mk, color=col, ls="none", label=bb + (" (quoted)" if "DINO" in bb else "")) for bb, (col, mk) in BB.items()]
fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(os.path.join(FIG, "three_backbones.png")); plt.savefig(os.path.join(FIG, "three_backbones.pdf")); plt.close()

json.dump({"alpha_pick": pick, "seeds": SEEDS, "alphas": ALPHAS, "lr_chosen": lrc}, open(os.path.join(R, "prithvi_numbers.json"), "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(main.round(2).to_string()); print(gd.round(2).assign(lr=gd.lr.map("{:.0e}".format)).to_string(index=False) if len(gd) else "no lr grid yet")
print(pd.DataFrame(sur_rows).round(1).to_string()); print(tri.round(1).to_string()); print(pick)
