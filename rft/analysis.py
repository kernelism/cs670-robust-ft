"""Post-hoc analysis, computed only from outputs/**/preds_<split>.parquet + metadata.parquet
(+ run.json for labels: method, backbone, lr, seed, alpha).

  python -m rft.analysis --outputs outputs --out analysis [--data_dir ~/data/fmow/compact]

Tables (CSV, tidy) in --out:
  runs.csv                 every run: acc per split, ID acc (id_test), OOD acc (test), worst-region OOD
                           (WILDS: excludes "Other"), worst-year OOD, ID-OOD gap, bootstrap 95% CIs
  selected.csv             per (backbone, subset, lora, method): HP chosen on mean id_val acc, mean/std over seeds
  wise.csv                 per WiSE group and alpha; alpha chosen on id_val and on val (OOD val)
Drift analysis on one representative run per (setting, method) (selected HP, lowest seed,
WiSE at the id_val alpha):
  per_year.csv, per_region.csv, per_class_drop.csv, class_region.csv, worst_region_classes.csv,
  shift_decomposition.csv, confusion_growth.csv, coverage_{region,year,class}.csv,
  method_deltas.csv, method_deltas_summary.csv
Figures in --out/figures: year_curve_*, class_drop_*, region_bars_*, wise_curve_*.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .data import load_metadata, stratified_subset
from .evaluate import read_preds
from .utils import resolve_data_dir

SPLITS = ("train", "id_val", "id_test", "val", "test")
METHOD_ORDER = ["zeroshot", "lp", "ft", "lpft", "wise"]
COMPARISONS = [("lpft", "ft"), ("wise", "ft"), ("lpft", "lp"), ("wise", "lp"), ("wise", "lpft")]
# Fixed method -> colour (validated categorical slots 1-5, light mode), never re-assigned by rank.
METHOD_COLORS = {"lp": "#257de0", "ft": "#f47230", "lpft": "#00b894", "wise": "#f2a600", "zeroshot": "#ee7fac"}
METHOD_MARKERS = {"lp": "o", "ft": "s", "lpft": "^", "wise": "D", "zeroshot": "v"}
METHOD_LABELS = {"lp": "LP", "ft": "FT", "lpft": "LP-FT", "wise": "WiSE-FT", "zeroshot": "Zero-shot"}
SETTING = ["backbone", "train_subset", "lora_rank"]


# ------------------------------------------------------------------------------- loading
def discover_runs(outputs) -> pd.DataFrame:
    outputs = Path(outputs)
    rows = []
    for d in sorted({p.parent for p in outputs.rglob("preds_*.parquet")}):
        info = {}
        if (d / "run.json").exists():
            info = json.loads((d / "run.json").read_text())
        splits = sorted(p.stem.removeprefix("preds_") for p in d.glob("preds_*.parquet"))
        rows.append(dict(run=d.relative_to(outputs).as_posix(), dir=str(d), method=info.get("method", "unknown"),
                         backbone=info.get("backbone", "unknown"), lr=info.get("lr"), seed=info.get("seed", 0),
                         train_subset=info.get("train_subset") or 0, lora_rank=info.get("lora_rank") or 0,
                         alpha=info.get("alpha"), wise_group=info.get("wise_group"),
                         ft_method=info.get("ft_method"), status=info.get("status", "done"),
                         splits=",".join(splits)))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["lr"] = pd.to_numeric(df["lr"], errors="coerce")
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").fillna(0).astype(int)
    return df


class PredCache:
    def __init__(self, meta):
        self.meta = meta
        self._c = {}

    def get(self, run_dir, split):
        key = (str(run_dir), split)
        if key not in self._c:
            p = Path(run_dir) / f"preds_{split}.parquet"
            self._c[key] = M.attach_meta(read_preds(p), self.meta) if p.exists() else None
        return self._c[key]


def run_metrics(run_dir, meta, n_boot=1000, seed=0, cache: PredCache | None = None) -> dict:
    cache = cache or PredCache(meta)
    r = {}
    for split in SPLITS:
        d = cache.get(run_dir, split)
        if d is not None:
            r[f"{split}_acc"] = M.accuracy(d)
            r[f"{split}_n"] = len(d)
    idd, ood, val = cache.get(run_dir, "id_test"), cache.get(run_dir, "test"), cache.get(run_dir, "val")
    if idd is not None:
        r["id_acc"] = M.accuracy(idd)
        r["id_acc_lo"], r["id_acc_hi"] = M.bootstrap_ci(idd, "acc", n_boot, seed)
    if ood is not None:
        r["ood_acc"] = M.accuracy(ood)
        r["ood_acc_lo"], r["ood_acc_hi"] = M.bootstrap_ci(ood, "acc", n_boot, seed)
        r["worst_region_ood"], r["worst_region_ood_name"] = M.worst_group(ood, "region_name")
        r["worst_region_ood_lo"], r["worst_region_ood_hi"] = M.bootstrap_ci(ood, "worst_region", n_boot, seed)
        r["worst_year_ood"], r["worst_year_ood_year"] = M.worst_group(ood, "year", exclude=())
    if val is not None:
        r["worst_region_val"], _ = M.worst_group(val, "region_name")
    if idd is not None and ood is not None:
        r["id_ood_gap"] = r["id_acc"] - r["ood_acc"]
        r["id_ood_gap_lo"], r["id_ood_gap_hi"] = M.gap_ci(idd, ood, n_boot, seed)
    return r


# ------------------------------------------------------------------------------- summary
def summarize(runs: pd.DataFrame, meta, n_boot, cache) -> pd.DataFrame:
    rows = []
    for _, run in runs.iterrows():
        rows.append({**run.to_dict(), **run_metrics(run.dir, meta, n_boot, cache=cache)})
    return pd.DataFrame(rows)


METRIC_COLS = ["id_val_acc", "val_acc", "id_acc", "ood_acc", "worst_region_ood", "worst_year_ood", "id_ood_gap"]


def _agg(group: pd.DataFrame) -> dict:
    out = dict(n_seeds=int(group.seed.nunique()), seeds=",".join(str(s) for s in sorted(group.seed.unique())))
    for c in METRIC_COLS:
        if c in group:
            out[c] = group[c].mean()
            out[f"{c}_std"] = group[c].std(ddof=1) if len(group) > 1 else np.nan
    # bootstrap CIs of the lowest-seed run (per-run sampling noise)
    first = group.sort_values("seed").iloc[0]
    for c in ["ood_acc", "worst_region_ood", "id_ood_gap", "id_acc"]:
        for s in ("lo", "hi"):
            if f"{c}_{s}" in group:
                out[f"{c}_{s}_seed{first.seed}"] = first[f"{c}_{s}"]
    out["rep_run"] = first.run
    out["rep_dir"] = first.dir
    return out


def select(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    non_wise = summary[summary.method != "wise"]
    for key, g in non_wise.groupby(SETTING + ["method"], dropna=False):
        cfg = g.groupby(g.lr.fillna(-1))["id_val_acc"].mean() if "id_val_acc" in g else None
        best_lr = cfg.idxmax() if cfg is not None and cfg.notna().any() else -1
        chosen = g[g.lr.fillna(-1) == best_lr]
        rows.append({**dict(zip(SETTING + ["method"], key)), "lr": None if best_lr == -1 else best_lr,
                     "n_configs": int(g.lr.fillna(-1).nunique()), **_agg(chosen)})
    w = wise_table(summary)
    if not w.empty:
        picked = w[w.chosen_on_id_val]
        for key, g in picked.groupby(SETTING, dropna=False):
            rows.append({**dict(zip(SETTING, key)), "method": "wise", "lr": g.lr.iloc[0],
                         "alpha": ",".join(f"{a:g}" for a in g.alpha), "n_configs": int(g.wise_group.nunique()),
                         **_agg(g)})
    return pd.DataFrame(rows)


def wise_table(summary: pd.DataFrame) -> pd.DataFrame:
    w = summary[summary.method == "wise"].copy()
    if w.empty:
        return w
    w["wise_group"] = w.wise_group.fillna(w.run.str.rsplit("/", n=1).str[0])
    w = w.sort_values(["wise_group", "alpha"])
    w["chosen_on_id_val"] = False
    w["chosen_on_val"] = False
    for _, g in w.groupby("wise_group"):
        if "id_val_acc" in g and g.id_val_acc.notna().any():
            w.loc[g.id_val_acc.idxmax(), "chosen_on_id_val"] = True
        if "val_acc" in g and g.val_acc.notna().any():
            w.loc[g.val_acc.idxmax(), "chosen_on_val"] = True
    return w


# ------------------------------------------------------------------------------- drift analysis
def representatives(selected: pd.DataFrame) -> pd.DataFrame:
    return selected[["method", *SETTING, "rep_run", "rep_dir"]].rename(columns={"rep_run": "run", "rep_dir": "dir"})


def _setting_meta(meta, train_subset, subset_seed=0):
    if not train_subset:
        return meta
    tr = meta[meta.split == "train"]
    keep = set(stratified_subset(tr, int(train_subset), subset_seed))
    return meta[(meta.split != "train") | meta.idx.isin(keep)]


def _setting_name(row):
    s = str(row.backbone)
    if row.train_subset:
        s += f"_n{int(row.train_subset)}"
    if row.lora_rank:
        s += f"_lora{int(row.lora_rank)}"
    return s


def drift_tables(reps: pd.DataFrame, meta, classes, cache, n_boot=1000) -> dict:
    T = {k: [] for k in ["per_year", "per_region", "per_class_drop", "class_region", "worst_region_classes",
                         "shift_decomposition", "confusion_growth"]}
    cat = dict(enumerate(classes)) if classes else {}
    for _, rep in reps.iterrows():
        smeta = _setting_meta(meta, rep.train_subset)
        tr = smeta[smeta.split == "train"]
        tag = dict(setting=_setting_name(rep), backbone=rep.backbone, method=rep.method, run=rep.run)
        idd, ood = cache.get(rep.dir, "id_test"), cache.get(rep.dir, "test")
        if idd is None or ood is None:
            continue
        n_tr = {by: tr.groupby(by).size() for by in ["region_name", "year", "y"]}
        n_tr_cr = tr.groupby(["y", "region_name"]).size()

        # per-year accuracy, every eval split this run has
        for split in ("id_val", "id_test", "val", "test"):
            d = cache.get(rep.dir, split)
            if d is None:
                continue
            g = M.group_accuracy(d, "year")
            g["split"] = split
            g["n_train"] = g.year.map(n_tr["year"]).fillna(0).astype(int)
            T["per_year"].append(g.assign(**tag))

        # per-region ID vs OOD
        gi = M.group_accuracy(idd, "region_name").set_index("region_name")
        go = M.group_accuracy(ood, "region_name").set_index("region_name")
        pr = pd.DataFrame({"n_id": gi.n, "acc_id": gi.acc}).join(
            pd.DataFrame({"n_ood": go.n, "acc_ood": go.acc}), how="outer")
        val = cache.get(rep.dir, "val")
        if val is not None:
            gv = M.group_accuracy(val, "region_name").set_index("region_name")
            pr = pr.join(pd.DataFrame({"n_val": gv.n, "acc_val": gv.acc}), how="outer")
        pr["acc_drop"] = pr.acc_id - pr.acc_ood
        pr["n_train"] = pr.index.map(n_tr["region_name"]).fillna(0).astype(int)
        pr["share_train"] = pr.n_train / max(1, len(tr))
        pr["excluded_from_worst"] = pr.index == M.OTHER_REGION
        T["per_region"].append(pr.reset_index().rename(columns={"index": "region_name"}).assign(**tag))

        # per-class ID->OOD drop, ranked
        pc = M.per_class_drop(idd, ood, n_boot=n_boot)
        pc.insert(1, "category", pc.y.map(cat))
        pc["n_train"] = pc.y.map(n_tr["y"]).fillna(0).astype(int)
        pc["rank"] = np.arange(1, len(pc) + 1)
        T["per_class_drop"].append(pc.assign(**tag))

        # class x region, and the worst OOD region in detail
        ci = M.group_accuracy(idd, ["y", "region_name"]).set_index(["y", "region_name"])
        co = M.group_accuracy(ood, ["y", "region_name"]).set_index(["y", "region_name"])
        cr = pd.DataFrame({"n_id": ci.n, "acc_id": ci.acc}).join(
            pd.DataFrame({"n_ood": co.n, "acc_ood": co.acc}), how="outer")
        cr["n_train"] = [int(n_tr_cr.get(k, 0)) for k in cr.index]
        cr = cr.reset_index()
        cr.insert(1, "category", cr.y.map(cat))
        cr[["n_id", "n_ood"]] = cr[["n_id", "n_ood"]].fillna(0).astype(int)
        cr["acc_drop"] = cr.acc_id - cr.acc_ood
        T["class_region"].append(cr.assign(**tag))
        _, worst = M.worst_group(ood, "region_name")
        wr = cr[(cr.region_name == worst) & (cr.n_ood > 0)].sort_values(["acc_ood", "n_ood"], ascending=[True, False])
        T["worst_region_classes"].append(wr.assign(**tag))

        # label/region mix vs appearance shift
        for by in ["y", "region_name", ["y", "region_name"]]:
            counts = tr.groupby(by).size()
            r = M.shift_decomposition(idd, ood, counts, by, n_boot=n_boot)
            T["shift_decomposition"].append({**tag, **r})

        # confusion pairs that grow under shift
        cg = M.confusion_growth(idd, ood).head(50)
        cg.insert(1, "true_category", cg.y.map(cat))
        cg.insert(3, "pred_category", cg.pred.map(cat))
        T["confusion_growth"].append(cg.assign(**tag))

    return {k: (pd.concat(v, ignore_index=True) if v and isinstance(v[0], pd.DataFrame) else pd.DataFrame(v))
            for k, v in T.items()}


def method_deltas(tables: dict):
    """OOD accuracy and ID->OOD drop per group, method vs method, per setting."""
    long = []
    specs = [("region", tables["per_region"], "region_name"),
             ("class", tables["per_class_drop"], "category" if tables["per_class_drop"].category.notna().any() else "y")]
    py = tables["per_year"]
    if not py.empty:
        yr = py[py.split == "test"].rename(columns={"acc": "acc_ood"})
        specs.append(("year_test", yr, "year"))
    for dim, t, col in specs:
        if t.empty:
            continue
        for setting, g in t.groupby("setting"):
            have = set(g.method)
            for a, b in COMPARISONS:
                if a not in have or b not in have:
                    continue
                ga, gb = g[g.method == a].set_index(col), g[g.method == b].set_index(col)
                common = ga.index.intersection(gb.index)
                for metric in ["acc_ood", "acc_drop"]:
                    if metric not in g:
                        continue
                    for grp in common:
                        va, vb = ga.at[grp, metric], gb.at[grp, metric]
                        if pd.isna(va) or pd.isna(vb):
                            continue
                        long.append(dict(setting=setting, backbone=g.backbone.iloc[0], dimension=dim, group=grp,
                                         comparison=f"{a} - {b}", metric=metric, value_a=va, value_b=vb,
                                         delta=va - vb,
                                         n_ood=int(ga.at[grp, "n_ood"]) if "n_ood" in ga else int(ga.at[grp, "n"])))
    long = pd.DataFrame(long)
    if long.empty:
        return long, long
    rows = []
    for key, g in long.groupby(["setting", "backbone", "dimension", "comparison", "metric"]):
        better = (g.delta > 0) if key[-1] == "acc_ood" else (g.delta < 0)
        worst_b = g.loc[g.value_b.idxmin()] if key[-1] == "acc_ood" else g.loc[g.value_b.idxmax()]
        w = g.n_ood / g.n_ood.sum()
        rows.append(dict(zip(["setting", "backbone", "dimension", "comparison", "metric"], key),
                         n_groups=len(g), n_improved=int(better.sum()), mean_delta=g.delta.mean(),
                         weighted_mean_delta=float((w * g.delta).sum()), median_delta=g.delta.median(),
                         baseline_worst_group=worst_b.group, delta_on_baseline_worst=worst_b.delta))
    return long, pd.DataFrame(rows)


# ------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
    return plt


def _methods_in(df):
    return sorted(df.method.unique(), key=lambda m: METHOD_ORDER.index(m) if m in METHOD_ORDER else 99)


def fig_year_curve(per_year, coverage_year, setting, path):
    plt = _plt()
    d = per_year[(per_year.setting == setting) & per_year.split.isin(["id_test", "val", "test"])]
    if d.empty:
        return
    fig, (ax, axc) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    for m in _methods_in(d):
        g = d[d.method == m].groupby("year")[["n", "correct"]].sum()
        ax.plot(g.index, g.correct / g.n, color=METHOD_COLORS.get(m, "#6a4ce2"), lw=2,
                marker=METHOD_MARKERS.get(m, "o"), ms=5, label=METHOD_LABELS.get(m, m))
    ood_start = d[d.split == "val"].year.min()
    if pd.notna(ood_start):
        for a in (ax, axc):
            a.axvline(ood_start - 0.5, color="#999999", lw=1, ls="--")
        ax.text(ood_start - 0.4, ax.get_ylim()[1], "OOD years", va="top", fontsize=8, color="#666666")
    ax.set_ylabel("accuracy (id_test + val + test)")
    fig.suptitle(f"{setting}: accuracy by year", x=0.01, ha="left", fontsize=10)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    cy = coverage_year.set_index("year").n_train
    axc.bar(cy.index, cy.values, color="#b9b9b9", width=0.8)
    axc.set_ylabel("train imgs")
    axc.set_xlabel("year")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_class_drop(per_class, setting, path, top=15):
    plt = _plt()
    d = per_class[per_class.setting == setting]
    if d.empty:
        return
    methods = _methods_in(d)
    ref = "ft" if "ft" in methods else methods[0]
    label_col = "category" if d.category.notna().any() else "y"
    order = d[d.method == ref].nlargest(top, "acc_drop")[label_col].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(order) * max(1, len(methods)) / 2 + 1.2))
    h = 0.8 / len(methods)
    for j, m in enumerate(methods):
        g = d[d.method == m].set_index(label_col).reindex(order)
        pos = np.arange(len(order)) - (j - (len(methods) - 1) / 2) * h  # first method on top
        err = np.vstack([g.acc_drop - g.acc_drop_lo, g.acc_drop_hi - g.acc_drop]) if m == ref else None
        ax.barh(pos, g.acc_drop, height=h * 0.9, color=METHOD_COLORS.get(m, "#6a4ce2"),
                label=METHOD_LABELS.get(m, m), xerr=err, error_kw=dict(lw=0.8, ecolor="#555555"))
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([str(o) for o in order], fontsize=8)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel("ID acc - OOD acc (id_test - test)")
    fig.suptitle(f"{setting}: classes with the largest ID->OOD drop under {METHOD_LABELS.get(ref, ref)} "
                 f"(95% CI on {METHOD_LABELS.get(ref, ref)})", x=0.01, ha="left", fontsize=9)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_region_bars(per_region, setting, path):
    plt = _plt()
    d = per_region[per_region.setting == setting]
    if d.empty:
        return
    methods = _methods_in(d)
    regions = d.drop_duplicates("region_name").copy()
    regions["_other"] = regions.region_name == M.OTHER_REGION
    regions = regions.sort_values(["_other", "n_train"], ascending=[True, False])
    names = regions.region_name.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    w = 0.8 / len(methods)
    for ax, col, title in ((axes[0], "acc_id", "ID (id_test)"), (axes[1], "acc_ood", "OOD (test)")):
        for j, m in enumerate(methods):
            g = d[d.method == m].set_index("region_name").reindex(names)
            pos = np.arange(len(names)) + (j - (len(methods) - 1) / 2) * w
            ax.bar(pos, g[col], width=w * 0.9, color=METHOD_COLORS.get(m, "#6a4ce2"), label=METHOD_LABELS.get(m, m))
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([f"{n}\n{int(t):,} train" for n, t in zip(names, regions.n_train)], fontsize=7)
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].set_ylabel("accuracy")
    fig.suptitle(f"{setting}: accuracy by region (\"Other\" is excluded from worst-region)", x=0.01, ha="left",
                 fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=len(methods), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_wise_curve(wise_g: pd.DataFrame, endpoints: pd.DataFrame, path, title):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for ax, ycol, ylab in ((axes[0], "ood_acc", "OOD acc (test)"), (axes[1], "worst_region_ood", "worst-region OOD acc")):
        ax.plot(wise_g.id_acc, wise_g[ycol], color=METHOD_COLORS["wise"], lw=2, marker="o", ms=4, label="WiSE-FT (alpha)")
        for _, r in wise_g.iterrows():
            if r.alpha in (0.0, 0.5, 1.0) or r.chosen_on_id_val or r.chosen_on_val:
                ax.annotate(f"{r.alpha:g}", (r.id_acc, r[ycol]), textcoords="offset points", xytext=(4, 4),
                            fontsize=7, color="#444444")
        for flag, mk, lab in (("chosen_on_id_val", "*", "alpha* on id_val"), ("chosen_on_val", "P", "alpha* on val")):
            s = wise_g[wise_g[flag]]
            ax.scatter(s.id_acc, s[ycol], marker=mk, s=90, color="#191919", zorder=5, label=lab)
        for _, e in endpoints.iterrows():
            if pd.notna(e.get(ycol)):
                ax.scatter(e.id_acc, e[ycol], marker=METHOD_MARKERS.get(e.method, "o"), s=55,
                           color=METHOD_COLORS.get(e.method, "#6a4ce2"), edgecolor="white", linewidth=1.5,
                           zorder=4, label=METHOD_LABELS.get(e.method, e.method))
        ax.set_xlabel("ID acc (id_test)")
        ax.set_ylabel(ylab)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--data_dir")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--include_incomplete", action="store_true")
    a = ap.parse_args(argv)
    data_dir = resolve_data_dir(a.data_dir)
    meta = load_metadata(data_dir)
    cpath = data_dir / "classes.json"
    classes = json.loads(cpath.read_text()) if cpath.exists() else None
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    cache = PredCache(meta)

    runs = discover_runs(a.outputs)
    if runs.empty:
        raise SystemExit(f"no preds_*.parquet under {a.outputs}")
    if not a.include_incomplete:
        runs = runs[runs.status != "incomplete"]
    summary = summarize(runs, meta, a.n_boot, cache)
    summary.drop(columns=["dir"]).to_csv(out / "runs.csv", index=False)
    selected = select(summary)
    selected.drop(columns=["rep_dir"]).to_csv(out / "selected.csv", index=False)
    wise = wise_table(summary)
    if not wise.empty:
        wise.drop(columns=["dir"]).to_csv(out / "wise.csv", index=False)
    print(f"{len(summary)} runs -> {out/'runs.csv'}; {len(selected)} selected rows -> {out/'selected.csv'}")

    reps = representatives(selected)
    tables = drift_tables(reps, meta, classes, cache, n_boot=a.n_boot)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    long, summ = method_deltas(tables)
    long.to_csv(out / "method_deltas.csv", index=False)
    summ.to_csv(out / "method_deltas_summary.csv", index=False)

    cat = dict(enumerate(classes)) if classes else {}
    covs = {}
    for name, by in (("region", "region_name"), ("year", "year"), ("class", "y")):
        parts = []
        for _, s in reps.drop_duplicates(SETTING).iterrows():
            c = M.coverage(_setting_meta(meta, s.train_subset), by)
            if by == "y":
                c.insert(1, "category", c.y.map(cat))
            parts.append(c.assign(setting=_setting_name(s)))
        covs[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        covs[name].to_csv(out / f"coverage_{name}.csv", index=False)

    for setting in tables["per_region"].setting.unique() if not tables["per_region"].empty else []:
        cy = covs["year"][covs["year"].setting == setting]
        fig_year_curve(tables["per_year"], cy, setting, out / "figures" / f"year_curve_{setting}.png")
        fig_class_drop(tables["per_class_drop"], setting, out / "figures" / f"class_drop_{setting}.png")
        fig_region_bars(tables["per_region"], setting, out / "figures" / f"region_bars_{setting}.png")
    if not wise.empty:
        for grp, g in wise.groupby("wise_group"):
            first = g.iloc[0]
            same = (summary.backbone == first.backbone) & (summary.train_subset == first.train_subset) & \
                   (summary.lora_rank == first.lora_rank)
            ends = selected[(selected.backbone == first.backbone) & (selected.train_subset == first.train_subset)
                            & (selected.lora_rank == first.lora_rank) & selected.method.isin(["lp", "ft", "lpft"])]
            ends = summary[same & summary.run.isin(ends.rep_run)]
            safe = grp.replace("/", "_")
            fig_wise_curve(g, ends, out / "figures" / f"wise_curve_{safe}.png",
                           f"{grp}: WiSE-FT, ID vs OOD as alpha goes 0 -> 1")
    print(f"drift tables + figures -> {out}")


if __name__ == "__main__":
    main()
