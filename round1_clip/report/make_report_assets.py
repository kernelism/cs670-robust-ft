#!/usr/bin/env python3
"""Report figures + numbers for the CLIP half. Reads ONLY ../out/preds/*.npz and the cache metadata;
every number written here is recomputed from per-example predictions (no hand-entered values).
Usage: python report/make_report_assets.py --out out --data data --report report"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--out", default="out"); p.add_argument("--data", default="data"); p.add_argument("--report", default="report")
a = p.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "clip_fmow"))
import clip_fmow as C

FIG = os.path.join(a.report, "figures"); os.makedirs(FIG, exist_ok=True)
SPL = ["id_val", "id_test", "val", "test"]
meta = {s: np.load(C.cache_paths(a.out, s)[1], allow_pickle=True) for s in SPL}
RN = list(meta["test"]["region_names"]); CN = C.class_names()
runs = {os.path.basename(f)[:-4]: dict(np.load(f)) for f in glob.glob(os.path.join(a.out, "preds", "*.npz"))}
corr = lambda r, s: runs[r][s].astype(int) == meta[s]["y"]
SEEDS = sorted({int(r.split("_s")[-1]) for r in runs if r.startswith("ft_zs_s")})

# validated reference palette (dataviz skill, categorical slots 1-6 in fixed order) + markers as 2nd encoding
COL = {"zeroshot": "#257de0", "linprobe": "#f47230", "ft_zs": "#00b894", "lpft": "#f2a600",
       "wise_zs": "#ee7fac", "wise_lp": "#008a17"}
MK = {"zeroshot": "o", "linprobe": "s", "ft_zs": "^", "lpft": "D", "wise_zs": "v", "wise_lp": "P"}
LAB = {"zeroshot": "Zero-shot", "linprobe": "Linear probe", "ft_zs": "FT", "lpft": "LP-FT",
       "wise_zs": "WiSE-FT (ZS start)", "wise_lp": "WiSE-FT (LP start)"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "savefig.dpi": 300})

def seed_runs(fam, alpha=None):
    if fam in ("zeroshot", "linprobe"): return [fam]
    if fam == "ft_zs": return [f"ft_zs_s{s}" for s in SEEDS]
    if fam == "lpft": return [f"lpft_s{s}" for s in SEEDS]
    if fam == "ft_rand": return [f"ft_rand_s{s}" for s in SEEDS if f"ft_rand_s{s}" in runs]
    return [f"{fam}_s{s}_a{alpha:.2f}" for s in SEEDS]

def stats(rs, fn):
    v = np.array([fn(r) for r in rs]); return 100 * v.mean(), (100 * v.std(ddof=1) if len(v) > 1 else float("nan"))

worst_year = lambda c, s: min(v[0] for v in C.group_acc(c, meta[s]["year"]).values())

# ---------- alpha selection (ID val primary, OOD val secondary)
ALPHAS = sorted({float(r.rsplit("_a", 1)[1]) for r in runs if r.startswith("wise_zs_s0_a")})
pick = {}
for fam in ["wise_zs", "wise_lp"]:
    idv = {al: np.mean([corr(r, "id_val").mean() for r in seed_runs(fam, al)]) for al in ALPHAS}
    oov = {al: np.mean([corr(r, "val").mean() for r in seed_runs(fam, al)]) for al in ALPHAS}
    pick[fam] = {"id_val": max(idv, key=idv.get), "ood_val": max(oov, key=oov.get)}

# ---------- main table with bootstrap CIs (seed 0) and mean ± std over seeds
rows = []
entries = [("zeroshot", None, ""), ("linprobe", None, ""), ("ft_zs", None, ""), ("lpft", None, "")]
for fam in ["wise_zs", "wise_lp"]:
    entries += [(fam, pick[fam]["id_val"], "ID val"), (fam, pick[fam]["ood_val"], "OOD val")]
if "ft_rand_s0" in runs: entries.append(("ft_rand", None, ""))
for fam, al, crit in entries:
    rs = seed_runs(fam, al)
    r0 = rs[0]
    c0 = corr(r0, "test")
    (lo, hi), (wlo, whi) = C.bootstrap_ci(c0, meta["test"]["region"], RN, n=1000, seed=0)
    row = {"family": fam, "alpha": al, "alpha_chosen_on": crit, "n_seeds": len(rs)}
    for k, fn in {"id_test": lambda r: corr(r, "id_test").mean(), "ood_test": lambda r: corr(r, "test").mean(),
                  "ood_worst_region": lambda r: C.worst_region(corr(r, "test"), meta["test"]["region"], RN)[0],
                  "ood_worst_year": lambda r: worst_year(corr(r, "test"), "test"),
                  "id_val": lambda r: corr(r, "id_val").mean(), "ood_val": lambda r: corr(r, "val").mean()}.items():
        row[k], row[k + "_std"] = stats(rs, fn)
    row.update({"seed0_run": r0, "ood_ci_lo": 100 * lo, "ood_ci_hi": 100 * hi, "wr_ci_lo": 100 * wlo, "wr_ci_hi": 100 * whi,
                "worst_region_name": C.worst_region(c0, meta["test"]["region"], RN)[1]})
    id_ci = C.bootstrap_ci(corr(r0, "id_test"), meta["id_test"]["region"], RN, n=1000, seed=0)[0]
    row["id_ci_lo"], row["id_ci_hi"] = 100 * id_ci[0], 100 * id_ci[1]
    rows.append(row)
main = pd.DataFrame(rows); main.to_csv(os.path.join(a.report, "main_table.csv"), index=False)

# ---------- figure 1: WiSE-FT curves
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1, 1]})
ins = ax[1]   # zoom on the high-alpha end, where selection happens
for fam in ["wise_zs", "wise_lp"]:
    xs, ys, ex, ey, wr, wre = [], [], [], [], [], []
    for al in ALPHAS:
        rs = seed_runs(fam, al)
        m, s = stats(rs, lambda r: corr(r, "id_test").mean()); xs.append(m); ex.append(s)
        m, s = stats(rs, lambda r: corr(r, "test").mean()); ys.append(m); ey.append(s)
        m, s = stats(rs, lambda r: C.worst_region(corr(r, "test"), meta["test"]["region"], RN)[0]); wr.append(m); wre.append(s)
    ax[0].errorbar(xs, ys, xerr=ex, yerr=ey, color=COL[fam], marker=MK[fam], label=LAB[fam], capsize=0, elinewidth=1)
    ax[2].errorbar(ALPHAS, wr, yerr=wre, color=COL[fam], marker=MK[fam], label=LAB[fam], capsize=2, elinewidth=1)
    ax[0].annotate("α=0", (xs[0], ys[0]), xytext=(5, -3), textcoords="offset points", fontsize=7, color="#666666")
    sel = [i for i, al in enumerate(ALPHAS) if al >= 0.5]
    ins.errorbar([xs[i] for i in sel], [ys[i] for i in sel], xerr=[ex[i] for i in sel], yerr=[ey[i] for i in sel],
                 color=COL[fam], marker=MK[fam], elinewidth=1, lw=1.5)
    for i in sel:
        ins.annotate(f"{ALPHAS[i]:g}", (xs[i], ys[i]), xytext=(-12 if fam == "wise_lp" else 4, 3 if fam == "wise_zs" else -9),
                     textcoords="offset points", fontsize=6, color="#666666")
    for crit, mk, sz in [("id_val", "*", 13), ("ood_val", "X", 9)]:
        i = ALPHAS.index(pick[fam][crit])
        ins.plot(xs[i], ys[i], marker=mk, ms=sz, mfc="none", mec="#191919", mew=1.0, ls="none", zorder=5)
ins.set_title("(b) zoom, α ≥ 0.5", fontsize=8); ins.set_xlabel("ID test accuracy (%)")
# (alpha=1 end of each curve is FT / LP-FT; alpha=0 end is zero-shot / linear probe)
ax[0].set_xlabel("ID test accuracy (%)"); ax[0].set_ylabel("OOD test accuracy (%)"); ax[0].legend(fontsize=6.5, loc="upper left")
ax[2].set_xlabel("mixing coefficient α"); ax[2].set_ylabel("OOD worst-region acc. (%)")
ax[0].set_title("(a) ID vs OOD, full path", fontsize=8); ax[2].set_title("(c) worst region (Africa) vs α", fontsize=8)
for lab, mk, sz in [("α picked on ID val", "*", 10), ("α picked on OOD val", "X", 7)]:
    ins.plot([], [], marker=mk, ms=sz, mfc="none", mec="#191919", ls="none", label=lab)
ins.legend(fontsize=6, loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "wise_curve.pdf")); plt.savefig(os.path.join(FIG, "wise_curve.png")); plt.close()

# ---------- per-year accuracy across all splits (ID test 2002-12, OOD val 13-15, OOD test 16-17)
HEAD = [("zeroshot", None), ("linprobe", None), ("ft_zs", None), ("lpft", None), ("wise_lp", pick["wise_lp"]["id_val"])]
yr_rows = []
for fam, al in HEAD:
    for s in ["id_test", "val", "test"]:
        for yv in np.unique(meta[s]["year"]):
            m = meta[s]["year"] == yv
            accs = [corr(r, s)[m].mean() for r in seed_runs(fam, al)]
            yr_rows.append({"family": fam, "split": s, "year": int(yv), "n": int(m.sum()),
                            "acc": 100 * np.mean(accs), "std": 100 * np.std(accs, ddof=1) if len(accs) > 1 else np.nan})
yr = pd.DataFrame(yr_rows); yr.to_csv(os.path.join(a.report, "by_year_all_splits.csv"), index=False)

fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.axvspan(2012.5, 2015.5, color="#f2f2f2", lw=0); ax.axvspan(2015.5, 2017.5, color="#e6e6e6", lw=0)
for x, t in [(2007.5, "ID test (2002–2012)"), (2014, "OOD val"), (2016.5, "OOD test")]:
    ax.text(x, 1.02, t, transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color="#666666")
for fam, al in HEAD:
    d = yr[yr.family == fam].sort_values("year")
    ax.plot(d.year, d.acc, color=COL[fam], marker=MK[fam], label=LAB[fam] + (f" α={al:g}" if al else ""))
ax.set_xticks(range(2002, 2018)); ax.set_xlim(2001.5, 2017.5); ax.set_ylabel("accuracy (%)")
ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14))
plt.tight_layout(); plt.savefig(os.path.join(FIG, "by_year.pdf")); plt.savefig(os.path.join(FIG, "by_year.png")); plt.close()

# ---------- region: ID test vs OOD test (mean over seeds)
rg_rows = []
for fam, al in HEAD + [("wise_zs", pick["wise_zs"]["ood_val"])]:
    for s in ["id_test", "test"]:
        for ri, name in enumerate(RN):
            m = meta[s]["region"] == ri
            if name == "Other" or m.sum() == 0: continue
            accs = [corr(r, s)[m].mean() for r in seed_runs(fam, al)]
            rg_rows.append({"family": fam, "alpha": al, "split": s, "region": name, "n": int(m.sum()),
                            "acc": 100 * np.mean(accs), "std": 100 * np.std(accs, ddof=1) if len(accs) > 1 else np.nan})
rg = pd.DataFrame(rg_rows); rg.to_csv(os.path.join(a.report, "by_region_id_vs_ood.csv"), index=False)

regions = ["Africa", "Americas", "Asia", "Europe", "Oceania"]
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for j, (fam, al) in enumerate([("zeroshot", None), ("ft_zs", None), ("wise_lp", pick["wise_lp"]["id_val"])]):
    off = (j - 1) * 0.22
    for i, rname in enumerate(regions):
        g = rg[(rg.family == fam) & (rg.region == rname)].set_index("split")["acc"]
        ax.plot([i + off, i + off], [g["id_test"], g["test"]], color=COL[fam], lw=1.5)
        ax.plot(i + off, g["id_test"], marker=MK[fam], mfc="white", mec=COL[fam], ms=5)
        ax.plot(i + off, g["test"], marker=MK[fam], color=COL[fam], ms=5)
    ax.plot([], [], color=COL[fam], marker=MK[fam], label=LAB[fam])
ax.plot([], [], marker="o", mfc="white", mec="#666666", ls="none", label="hollow = ID test, filled = OOD test")
ax.set_xticks(range(len(regions))); ax.set_xticklabels(regions); ax.set_ylabel("accuracy (%)")
ax.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "by_region.pdf")); plt.savefig(os.path.join(FIG, "by_region.png")); plt.close()

# ---------- Africa diagnosis: composition and single-unit residential (SUR)
ds = C.load_wilds(a.data, False)
def comp(split):
    md = ds.get_subset(split).metadata_array.numpy()
    return pd.DataFrame({"region": [RN[i] for i in md[:, 0]], "year": md[:, 1] + 2002, "y": [CN[i] for i in md[:, 2]]})
tr, te = comp("train"), comp("test")
af = RN.index("Africa"); k_sur = CN.index("single-unit residential"); k_pow = CN.index("place of worship")
diag = {"train_region_share_pct": (100 * tr.region.value_counts(normalize=True)).round(2).to_dict(),
        "ood_test_region_share_pct": (100 * te.region.value_counts(normalize=True)).round(2).to_dict(),
        "train_africa_n": int((tr.region == "Africa").sum()), "ood_test_africa_n": int((te.region == "Africa").sum()),
        "train_africa_by_year": {int(k): int(v) for k, v in tr[tr.region == "Africa"].year.value_counts().sort_index().items()},
        "train_africa_top_classes_pct": (100 * tr[tr.region == "Africa"].y.value_counts(normalize=True).head(6)).round(1).to_dict(),
        "ood_test_africa_top_classes_pct": (100 * te[te.region == "Africa"].y.value_counts(normalize=True).head(6)).round(1).to_dict(),
        "train_all_top_classes_pct": (100 * tr.y.value_counts(normalize=True).head(6)).round(1).to_dict()}
y, rgn = meta["test"]["y"], meta["test"]["region"]
sur_rows = []
for fam, al in HEAD + [("wise_zs", pick["wise_zs"]["ood_val"])]:
    vals = {"sur_acc_africa": [], "sur_acc_elsewhere": [], "sur_to_pow_africa": [], "africa_acc_excl_sur": [], "nonafrica_acc": []}
    for r in seed_runs(fam, al):
        pr = runs[r]["test"].astype(int)
        ma, mo = (y == k_sur) & (rgn == af), (y == k_sur) & (rgn != af)
        vals["sur_acc_africa"].append((pr[ma] == k_sur).mean()); vals["sur_acc_elsewhere"].append((pr[mo] == k_sur).mean())
        vals["sur_to_pow_africa"].append((pr[ma] == k_pow).mean())
        mx = (rgn == af) & (y != k_sur); vals["africa_acc_excl_sur"].append((pr[mx] == y[mx]).mean())
        mn = (rgn != af) & (rgn != RN.index("Other")); vals["nonafrica_acc"].append((pr[mn] == y[mn]).mean())
    sur_rows.append({"family": fam, "alpha": al, **{k: 100 * np.mean(v) for k, v in vals.items()}})
sur = pd.DataFrame(sur_rows); sur.to_csv(os.path.join(a.report, "africa_diagnosis.csv"), index=False)
diag["n_sur_africa_test"] = int(((y == k_sur) & (rgn == af)).sum())

# ---------- class drops / confusions in Africa, averaged over FT seeds
cls = []
for k in range(62):
    m_af, m_all = (y == k) & (rgn == af), (y == k)
    if m_af.sum() < 10: continue
    a_af = np.mean([corr(r, "test")[m_af].mean() for r in seed_runs("ft_zs")])
    a_ot = np.mean([corr(r, "test")[m_all & (rgn != af)].mean() for r in seed_runs("ft_zs")])
    z_af = corr("zeroshot", "test")[m_af].mean()
    cls.append({"class": CN[k], "n_africa": int(m_af.sum()), "ft_acc_africa": 100 * a_af, "ft_acc_other_regions": 100 * a_ot,
                "drop": 100 * (a_ot - a_af), "lost_correct": (a_ot - a_af) * m_af.sum(), "zeroshot_acc_africa": 100 * z_af})
cls = pd.DataFrame(cls).sort_values("drop", ascending=False); cls.to_csv(os.path.join(a.report, "africa_class_drop_ft.csv"), index=False)
conf = []
for r in seed_runs("ft_zs"):
    pr = runs[r]["test"].astype(int); m = (rgn == af) & (pr != y)
    conf += list(zip(y[m], pr[m]))
cf = pd.Series(conf).value_counts().head(10)
cf = pd.DataFrame([{"true": CN[t], "predicted": CN[q], "count_mean_per_seed": n / len(SEEDS)} for (t, q), n in cf.items()])
cf.to_csv(os.path.join(a.report, "africa_top_confusions_ft.csv"), index=False)
n_err_af = np.mean([((rgn == af) & (runs[r]["test"].astype(int) != y)).sum() for r in seed_runs("ft_zs")])
diag["ft_africa_errors_per_seed"] = float(n_err_af)

# ---------- region x year on the OOD splits (is the 2017 drop a region-mix effect?) + train counts per year
ry = []
for fam, al in [("zeroshot", None), ("ft_zs", None), ("lpft", None), ("wise_lp", pick["wise_lp"]["id_val"])]:
    for s in ["val", "test"]:
        for yv in np.unique(meta[s]["year"]):
            for ri, name in enumerate(RN):
                m = (meta[s]["year"] == yv) & (meta[s]["region"] == ri)
                if name == "Other" or m.sum() == 0: continue
                ry.append({"family": fam, "split": s, "year": int(yv), "region": name, "n": int(m.sum()),
                           "acc": 100 * np.mean([corr(r, s)[m].mean() for r in seed_runs(fam, al)])})
            m = (meta[s]["year"] == yv) & (meta[s]["region"] != af) & (meta[s]["region"] != RN.index("Other"))
            ry.append({"family": fam, "split": s, "year": int(yv), "region": "ALL_EXCEPT_AFRICA", "n": int(m.sum()),
                       "acc": 100 * np.mean([corr(r, s)[m].mean() for r in seed_runs(fam, al)])})
pd.DataFrame(ry).to_csv(os.path.join(a.report, "region_by_year_ood.csv"), index=False)
diag["train_n_by_year"] = {int(k): int(v) for k, v in tr.year.value_counts().sort_index().items()}
diag["ood_africa_share_by_year_pct"] = {int(yv): round(100 * float((te[te.year == yv].region == "Africa").mean()), 1) for yv in sorted(te.year.unique())}

json.dump({"alpha_pick": pick, "seeds": SEEDS, "alphas": ALPHAS, "africa": diag}, open(os.path.join(a.report, "report_numbers.json"), "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(main.round(2).to_string()); print(sur.round(1).to_string()); print(cls.head(12).round(1).to_string()); print(cf.to_string())
print(json.dumps({"alpha_pick": pick, "africa": diag}, indent=1))


# ---------- lr grid (seed 0, chosen on ID val; matches the DINOv2 protocol)
import re as _re
g = []
for r in runs:
    m = _re.fullmatch(r"(ft_zs|lpft|ft_rand)(?:_lr([0-9e.-]+))?_s0", r)
    if m:
        g.append({"method": m.group(1), "lr": float(m.group(2) or 3e-5),
                  "id_val": 100 * corr(r, "id_val").mean(), "id_test": 100 * corr(r, "id_test").mean(),
                  "ood_test": 100 * corr(r, "test").mean(),
                  "ood_worst_region": 100 * C.worst_region(corr(r, "test"), meta["test"]["region"], RN)[0]})
if g:
    import pandas as _pd
    gd = _pd.DataFrame(g).sort_values(["method", "lr"])
    gd["chosen"] = gd.groupby("method")["id_val"].transform("max") == gd["id_val"]
    gd.to_csv(os.path.join(a.report, "lr_grid_seed0.csv"), index=False)
    print(gd.round(2).to_string(index=False))
