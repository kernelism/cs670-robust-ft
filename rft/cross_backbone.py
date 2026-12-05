"""CLIP ViT-B/16 (teammate) vs DINOv2 ViT-B/14 (ours): one table and poster figures from saved predictions.

  python -m rft.cross_backbone --dino_outputs kaggle_runs/final/outputs --dino_analysis kaggle_runs/final/analysis \
      --clip_dir results/clip --data_dir ~/data/fmow/compact --out results/cross_backbone

Inputs
  DINOv2: <dino_outputs>/<run>/preds_<split>.parquet (idx, y, pred).
  CLIP:   <clip_dir>/preds/<run>.npz, keys id_val/id_test/val/test = predicted class per example in WILDS split
          order. No labels: they are attached from metadata.parquet rows of that split sorted by idx, and the
          resulting accuracies are checked against <clip_dir>/results/per_run.csv before anything else runs.

Conventions (both backbones): accuracy in %; ID = id_test, OOD = test; worst region over OOD test excluding
"Other"; worst year = min over OOD-test years; seeded methods = mean and sample std (ddof=1) over seeds 0-2;
WiSE alpha chosen per seed by max id_val accuracy on the CLIP grid {0,.2,.4,.5,.6,.8,1} (OOD-val choice is a
secondary column).

Outputs in --out: cross_backbone_table.csv, alignment_check.csv, wise_curves.csv, region_both.csv,
year_africa.csv, africa_house_diag.csv, fig_{wise_both,region_both,year_africa}.{png,pdf}, summary.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .data import load_metadata
from .evaluate import read_preds
from .utils import resolve_data_dir

EVAL_SPLITS = ("id_val", "id_test", "val", "test")
ALPHA_GRID = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)  # the CLIP half's grid; used for both backbones
SEEDS = (0, 1, 2)
REGIONS = ("Africa", "Americas", "Asia", "Europe", "Oceania")
SUR, POW = "single-unit_residential", "place_of_worship"
MIN_YEAR_N = 50
ALIGN_TOL_PTS = 0.01

DINO, CLIP = "DINOv2 ViT-B/14", "CLIP ViT-B/16"
# Categorical slots 1 and 2 of the validated palette; tints for the ID companion marks.
COLOR = {DINO: "#257de0", CLIP: "#f47230"}
TINT = {DINO: "#9dc8f7", CLIP: "#f9c0a2"}
MARKER = {DINO: "o", CLIP: "s"}
INK, INK2, GRID_C, AXIS_C = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

DINO_RUNS = {
    "LP": ["lp_dinov2_vitb14"],
    "FT": [f"ft_dinov2_vitb14_lr3e-05_s{s}" for s in SEEDS],
    "LP-FT": [f"lpft_dinov2_vitb14_lr3e-05_s{s}" for s in SEEDS],
}
DINO_WISE = [f"wise_lpft_dinov2_vitb14_lr3e-05_s{s}" for s in SEEDS]
CLIP_RUNS = {
    "Zero-shot": ["zeroshot"],
    "LP": ["linprobe"],
    "FT": [f"ft_zs_s{s}" for s in SEEDS],
    "FT random head": ["ft_rand_s0"],
    "LP-FT": [f"lpft_s{s}" for s in SEEDS],
}
CLIP_WISE = {"WiSE-LP": "wise_lp", "WiSE-ZS": "wise_zs"}
METHOD_ORDER = ["Zero-shot", "LP", "FT", "FT random head", "LP-FT", "WiSE-LP", "WiSE-ZS"]


# ------------------------------------------------------------------------------- loading
def split_meta(meta: pd.DataFrame) -> dict:
    """Metadata rows of each eval split sorted by idx: the assumed WILDS split order."""
    return {s: meta[meta.split == s].sort_values("idx").reset_index(drop=True) for s in EVAL_SPLITS}


def align_clip_split(pred: np.ndarray, rows: pd.DataFrame) -> pd.DataFrame:
    """Attach labels/metadata to a label-free prediction array, position i <-> i-th row of `rows`."""
    pred = np.asarray(pred)
    if pred.ndim != 1 or len(pred) != len(rows):
        raise ValueError(f"prediction length {pred.shape} != split size {len(rows)}")
    d = rows.copy()
    d["pred"] = pred.astype(np.int64)
    d["correct"] = d["y"].to_numpy() == d["pred"].to_numpy()
    return d


def load_clip_run(path, smeta: dict) -> dict:
    z = np.load(path)
    return {s: align_clip_split(z[s], smeta[s]) for s in EVAL_SPLITS}


def load_dino_run(run_dir, meta: pd.DataFrame) -> dict:
    out = {}
    for s in EVAL_SPLITS:
        d = M.attach_meta(read_preds(Path(run_dir) / f"preds_{s}.parquet"), meta)
        if d["region_name"].isna().any():
            raise ValueError(f"{run_dir}/{s}: idx not in metadata")
        out[s] = d
    return out


# ------------------------------------------------------------------------------- metrics
def run_summary(run: dict) -> dict:
    """Per-run metrics in %, same definitions for both backbones."""
    r = {f"{s}_acc": 100 * M.accuracy(run[s]) for s in EVAL_SPLITS}
    wr, wr_name = M.worst_group(run["test"], "region_name")  # excludes "Other"
    wy, wy_year = M.worst_group(run["test"], "year", exclude=())
    r.update(id_test=r["id_test_acc"], ood_test=r["test_acc"], id_val=r["id_val_acc"], ood_val=r["val_acc"],
             worst_region=100 * wr, worst_region_name=wr_name, worst_year=100 * wy,
             worst_year_which=int(wy_year), gap=r["id_test_acc"] - r["test_acc"])
    return r


def select_alpha(per_alpha: dict, key: str = "id_val", grid=ALPHA_GRID) -> float:
    """alpha with max `key` among alphas on `grid` (ties -> smallest alpha)."""
    cands = sorted(a for a in per_alpha if any(np.isclose(a, g) for g in grid))
    if not cands:
        raise ValueError("no alpha on the grid")
    vals = [per_alpha[a][key] for a in cands]
    return cands[int(np.argmax(vals))]


NUM_COLS = ["id_test", "ood_test", "worst_region", "worst_year", "gap", "id_val", "ood_val"]


def agg_seeds(rows: list) -> dict:
    """Mean and sample std (ddof=1; NaN for one seed) of per-seed summaries."""
    df = pd.DataFrame(rows)
    out = {"n_seeds": len(df)}
    for c in NUM_COLS:
        out[c] = float(df[c].mean())
        out[f"{c}_std"] = float(df[c].std(ddof=1)) if len(df) > 1 else float("nan")
    out["worst_region_name"] = "/".join(sorted(set(df.worst_region_name)))
    out["worst_year_which"] = "/".join(str(y) for y in sorted(set(df.worst_year_which)))
    return out


def group_acc_pct(d: pd.DataFrame, by) -> pd.DataFrame:
    g = M.group_accuracy(d, by)
    g["acc"] = 100 * g["acc"]
    return g


# ------------------------------------------------------------------------------- alignment check
def alignment_check(clip_runs: dict, per_run_csv) -> pd.DataFrame:
    ref = pd.read_csv(per_run_csv).set_index("run")
    pairs = [("id_val_acc", "acc_id_val"), ("id_test_acc", "acc_id_test"), ("val_acc", "acc_val"),
             ("test_acc", "acc_test"), ("worst_region", "test_worst_region"), ("worst_year", "test_worst_year")]
    rows = []
    for run, r in clip_runs.items():
        if run not in ref.index:
            continue
        s = run_summary(r)
        for ours, theirs in pairs:
            rows.append(dict(run=run, metric=ours, ours=s[ours], teammate=100 * ref.loc[run, theirs],
                             abs_diff_pts=abs(s[ours] - 100 * ref.loc[run, theirs])))
        rows.append(dict(run=run, metric="worst_region_name", ours=s["worst_region_name"],
                         teammate=ref.loc[run, "test_worst_region_name"],
                         abs_diff_pts=0.0 if s["worst_region_name"] == ref.loc[run, "test_worst_region_name"]
                         else np.inf))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- tables
def build_runs(args, meta):
    smeta = split_meta(meta)
    clip_dir = Path(args.clip_dir)
    clip = {p.stem: load_clip_run(p, smeta) for p in sorted((clip_dir / "preds").glob("*.npz"))}
    dino = {}
    out = Path(args.dino_outputs)
    for runs in DINO_RUNS.values():
        for r in runs:
            dino[r] = load_dino_run(out / r, meta)
    dino_wise = {}  # (seed, alpha) -> run
    for s, g in enumerate(DINO_WISE):
        for d in sorted((out / g).glob("a*")):
            dino_wise[(s, float(d.name[1:]))] = load_dino_run(d, meta)
    clip_wise = {}  # (family, seed, alpha) -> run
    for fam in CLIP_WISE.values():
        for s in SEEDS:
            for a in ALPHA_GRID:
                clip_wise[(fam, s, a)] = clip[f"{fam}_s{s}_a{a:.2f}"]
    return clip, dino, dino_wise, clip_wise


def wise_rows(per_seed_alpha: dict) -> tuple:
    """per_seed_alpha: seed -> {alpha: summary}. Returns (id_val-chosen agg, OOD-val-chosen agg)."""
    chosen = {}
    for key in ("id_val", "ood_val"):
        picks = {s: select_alpha(pa, key) for s, pa in per_seed_alpha.items()}
        agg = agg_seeds([per_seed_alpha[s][a] for s, a in picks.items()])
        agg["alpha"] = "/".join(f"{picks[s]:g}" for s in sorted(picks))
        chosen[key] = agg
    return chosen["id_val"], chosen["ood_val"]


def build_table(clip, dino, dino_wise, clip_wise):
    rows, sums = [], {}
    for backbone, spec, runs in ((DINO, DINO_RUNS, dino), (CLIP, CLIP_RUNS, clip)):
        for method, names in spec.items():
            per = [run_summary(runs[n]) for n in names]
            sums[(backbone, method)] = per
            rows.append(dict(backbone=backbone, method=method, runs=";".join(names), **agg_seeds(per)))
    # WiSE
    dino_pa = {s: {a: run_summary(r) for (ss, a), r in dino_wise.items() if ss == s} for s in SEEDS}
    wise_specs = [(DINO, "WiSE-LP", dino_pa, "wise_lpft_dinov2_vitb14_lr3e-05_s{0,1,2}")]
    for method, fam in CLIP_WISE.items():
        pa = {s: {a: run_summary(clip_wise[(fam, s, a)]) for a in ALPHA_GRID} for s in SEEDS}
        wise_specs.append((CLIP, method, pa, f"{fam}_s{{0,1,2}}"))
    per_alpha_all = {}
    for backbone, method, pa, name in wise_specs:
        per_alpha_all[(backbone, method)] = pa
        idv, oodv = wise_rows(pa)
        row = dict(backbone=backbone, method=method, runs=name, **idv)
        row["alpha_idval"] = row.pop("alpha")
        row.update(alpha_oodval=oodv["alpha"], id_test_oodval=oodv["id_test"], ood_test_oodval=oodv["ood_test"],
                   worst_region_oodval=oodv["worst_region"], worst_year_oodval=oodv["worst_year"])
        rows.append(row)
    t = pd.DataFrame(rows)
    t["_b"] = t.backbone.map({DINO: 0, CLIP: 1})
    t["_m"] = t.method.map(METHOD_ORDER.index)
    t = t.sort_values(["_b", "_m"]).drop(columns=["_b", "_m"]).reset_index(drop=True)
    cols = ["backbone", "method", "n_seeds", "alpha_idval", "id_test", "id_test_std", "ood_test", "ood_test_std",
            "worst_region", "worst_region_std", "worst_region_name", "worst_year", "worst_year_std",
            "worst_year_which", "gap", "gap_std", "id_val", "id_val_std", "ood_val", "ood_val_std",
            "alpha_oodval", "id_test_oodval", "ood_test_oodval", "worst_region_oodval", "worst_year_oodval", "runs"]
    t = t[cols].rename(columns={"gap": "id_ood_gap", "gap_std": "id_ood_gap_std"})
    return t, per_alpha_all


def wise_curves(per_alpha_all) -> pd.DataFrame:
    rows = []
    label = {(DINO, "WiSE-LP"): "LP -> LP-FT", (CLIP, "WiSE-LP"): "LP -> LP-FT", (CLIP, "WiSE-ZS"): "zero-shot -> FT"}
    for (backbone, method), pa in per_alpha_all.items():
        alphas = sorted(set.intersection(*(set(v) for v in pa.values())))
        for a in alphas:
            agg = agg_seeds([pa[s][a] for s in pa])
            rows.append(dict(backbone=backbone, method=method, path=label[(backbone, method)], alpha=a,
                             on_clip_grid=any(np.isclose(a, g) for g in ALPHA_GRID),
                             **{k: agg[k] for k in ["n_seeds", "id_test", "id_test_std", "ood_test", "ood_test_std",
                                                    "id_val", "ood_val", "worst_region"]}))
    return pd.DataFrame(rows)


def region_table(dino, clip) -> pd.DataFrame:
    rows = []
    for backbone, runs, names in ((DINO, dino, DINO_RUNS["FT"]), (CLIP, clip, CLIP_RUNS["FT"])):
        per = []
        for n in names:
            gi = group_acc_pct(runs[n]["id_test"], "region_name").set_index("region_name")
            go = group_acc_pct(runs[n]["test"], "region_name").set_index("region_name")
            for reg in REGIONS:
                per.append(dict(region=reg, run=n, n_id=gi.n.get(reg, 0), id_acc=gi.acc.get(reg, np.nan),
                                n_ood=go.n.get(reg, 0), ood_acc=go.acc.get(reg, np.nan)))
        p = pd.DataFrame(per)
        g = p.groupby("region", sort=False).agg(n_id=("n_id", "first"), n_ood=("n_ood", "first"),
                                                id_acc=("id_acc", "mean"), id_std=("id_acc", "std"),
                                                ood_acc=("ood_acc", "mean"), ood_std=("ood_acc", "std"),
                                                n_seeds=("run", "size")).reset_index()
        g["drop"] = g.id_acc - g.ood_acc
        g.insert(0, "method", "FT")
        g.insert(0, "backbone", backbone)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def year_table(dino, clip) -> pd.DataFrame:
    """Accuracy by year x {Africa, elsewhere}, all eval splits pooled (years do not overlap across ID / OOD val /
    OOD test; id_val and id_test both cover 2002-2012), FT seed mean."""
    rows = []
    for backbone, runs, names in ((DINO, dino, DINO_RUNS["FT"]), (CLIP, clip, CLIP_RUNS["FT"])):
        per = []
        for n in names:
            d = pd.concat([runs[n][s] for s in EVAL_SPLITS], ignore_index=True)
            d["group"] = np.where(d.region_name == "Africa", "Africa", "Elsewhere")
            g = group_acc_pct(d, ["group", "year"])
            g["run"] = n
            per.append(g)
        p = pd.concat(per)
        g = p.groupby(["group", "year"]).agg(n=("n", "first"), acc=("acc", "mean"), acc_std=("acc", "std"),
                                             n_seeds=("run", "size")).reset_index()
        g.insert(0, "method", "FT")
        g.insert(0, "backbone", backbone)
        rows.append(g)
    t = pd.concat(rows, ignore_index=True)
    t["year_split"] = np.select([t.year <= 2012, t.year <= 2015], ["ID (id_val+id_test)", "OOD val"], "OOD test")
    t["plotted"] = t.n >= MIN_YEAR_N
    t["note"] = np.where(t.plotted, "", f"n < {MIN_YEAR_N}: not plotted")
    return t


def africa_house_diag(dino, clip, classes) -> pd.DataFrame:
    sur, pow_ = classes.index(SUR), classes.index(POW)
    specs = [(DINO, m, DINO_RUNS[m], dino) for m in ("LP", "FT", "LP-FT")]
    specs += [(CLIP, m, CLIP_RUNS[m], clip) for m in ("LP", "FT", "FT random head", "LP-FT")]
    rows = []
    for backbone, method, names, runs in specs:
        per = []
        for n in names:
            d = runs[n]["test"]
            d = d[d.y == sur]
            r = {}
            for grp, mask in (("africa", d.region_name == "Africa"), ("elsewhere", d.region_name != "Africa")):
                x = d[mask]
                r[f"n_sur_{grp}"] = len(x)
                r[f"sur_acc_{grp}"] = 100 * float((x.pred == sur).mean())
                r[f"sur_to_pow_{grp}"] = 100 * float((x.pred == pow_).mean())
            per.append(r)
        p = pd.DataFrame(per)
        row = dict(backbone=backbone, method=method, n_seeds=len(p),
                   n_sur_africa=int(p.n_sur_africa.iloc[0]), n_sur_elsewhere=int(p.n_sur_elsewhere.iloc[0]))
        for c in ("sur_acc_africa", "sur_acc_elsewhere", "sur_to_pow_africa", "sur_to_pow_elsewhere"):
            row[c] = float(p[c].mean())
            row[f"{c}_std"] = float(p[c].std(ddof=1)) if len(p) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.fontsize": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS_C,
        "axes.linewidth": 1.0, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08})
    return plt


def _save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")


def fig_wise_both(curves: pd.DataFrame, table: pd.DataFrame, out: Path):
    plt = _plt()
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    lo_x, hi_x, lo_y, hi_y = 38, 76, 37, 67
    ax.plot([lo_x, hi_y], [lo_x, hi_y], color=AXIS_C, lw=1, zorder=1)
    ax.text(57.0, 58.4, "ID = OOD", color=INK2, fontsize=10, rotation=36, ha="center", va="bottom")
    lead = dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=2, shrinkB=5)

    def curve(backbone, method, **kw):
        c = curves[(curves.backbone == backbone) & (curves.method == method)].sort_values("alpha")
        color = kw.get("color", COLOR[backbone])
        ax.plot(c.id_test, c.ood_test, color=color, ls=kw.get("ls", "-"), lw=kw.get("lw", 2), zorder=kw.get("z", 3))
        ax.scatter(c.id_test, c.ood_test, s=kw.get("s", 28), marker=MARKER[backbone], color=color,
                   edgecolors="white", linewidths=1.2, zorder=kw.get("z", 3) + 0.1)
        return c.set_index("alpha")

    zs_ls = (0, (4, 2.5))
    curve(CLIP, "WiSE-ZS", color=TINT[CLIP], ls=zs_ls, lw=1.6, z=2, s=18)
    cl = curve(CLIP, "WiSE-LP")
    dn = curve(DINO, "WiSE-LP")

    # sparse alpha marks (0, 0.5, 1): DINOv2 (lower curve) below-right, CLIP (upper curve) above-left
    def amark(c, a, dx, dy, ha, va="center"):
        x, y = c.loc[a, "id_test"], c.loc[a, "ood_test"]
        ax.text(x + dx, y + dy, f"α={a:g}", fontsize=10, color=INK2, ha=ha, va=va)

    amark(dn, 0.0, 0.5, -1.2, "left")
    amark(dn, 0.5, 0.5, -1.3, "left")
    amark(dn, 1.0, 0.6, 0.0, "left")
    amark(cl, 0.0, -0.6, 0.0, "right")
    amark(cl, 0.5, -0.5, 1.2, "right")
    amark(cl, 1.0, 0.5, -1.0, "left")

    # FT points (seed means), labelled with leader lines
    def ft_point(backbone, method, filled, label, xy_text, ha="left", va="center"):
        r = table[(table.backbone == backbone) & (table.method == method)].iloc[0]
        ax.scatter([r.id_test], [r.ood_test], s=90, marker="D", zorder=5, linewidths=1.8,
                   facecolors=COLOR[backbone] if filled else "white",
                   edgecolors=COLOR[backbone] if not filled else "white")
        ax.annotate(label, (r.id_test, r.ood_test), xytext=xy_text, fontsize=10.5, color=INK, ha=ha, va=va,
                    arrowprops=lead)

    ft_point(DINO, "FT", True, "DINOv2 FT (random head)", (69.6, 65.8), ha="right")
    ft_point(CLIP, "FT", True, "CLIP FT\n(zero-shot head)", (70.6, 57.6))
    ft_point(CLIP, "FT random head", False, "CLIP FT\n(random head, 1 seed)", (69.0, 53.4), ha="center")

    handles = [Line2D([], [], color=COLOR[DINO], marker=MARKER[DINO], markeredgecolor="white", ms=7,
                      label="DINOv2 ViT-B/14 WiSE: LP → LP-FT"),
               Line2D([], [], color=COLOR[CLIP], marker=MARKER[CLIP], markeredgecolor="white", ms=7,
                      label="CLIP ViT-B/16 WiSE: LP → LP-FT"),
               Line2D([], [], color=TINT[CLIP], ls=zs_ls, lw=1.6, marker=MARKER[CLIP], markeredgecolor="white",
                      ms=5, label="CLIP WiSE: zero-shot → FT\n(α=0 at 21.1, 23.4: off chart)"),
               Line2D([], [], color="none", marker="D", markerfacecolor=INK2, markeredgecolor="white", ms=8,
                      label="full fine-tune (FT)")]
    ax.legend(handles=handles, loc="lower right", handlelength=2.2, fontsize=10, labelspacing=0.6)
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(lo_y, hi_y)
    ax.set_xlabel("ID test accuracy (%)")
    ax.set_ylabel("OOD test accuracy (%)")
    ax.set_title("WiSE-FT: ID vs OOD test accuracy, mean of 3 seeds", loc="left", color=INK)
    _save(fig, out, "fig_wise_both")
    plt.close(fig)


def fig_region_both(reg: pd.DataFrame, out: Path):
    plt = _plt()
    d = reg.set_index(["backbone", "region"])
    order = list(d.loc[DINO].sort_values("drop", ascending=False).index)  # by DINOv2 FT drop, largest first
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(order))
    off = {DINO: -0.2, CLIP: 0.2}
    for b in (DINO, CLIP):
        dd = d.loc[b].reindex(order)
        ax.bar(x + off[b], dd.id_acc, width=0.36, color=TINT[b], zorder=2, linewidth=0)
        ax.bar(x + off[b], dd.ood_acc, width=0.2, color=COLOR[b], zorder=3, linewidth=0)
    # label the biggest drop only
    a = order[0]
    for b in (DINO, CLIP):
        r = d.loc[(b, a)]
        ax.annotate(f"−{r['drop']:.0f}", (order.index(a) + off[b], r.ood_acc), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=10.5, color=INK,
                    fontweight="bold")
    from matplotlib.patches import Patch
    handles = [Patch(color=COLOR[DINO], label="DINOv2 OOD test"), Patch(color=TINT[DINO], label="DINOv2 ID test"),
               Patch(color=COLOR[CLIP], label="CLIP OOD test"), Patch(color=TINT[CLIP], label="CLIP ID test")]
    ax.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.0), columnspacing=1.2,
              handlelength=1.2)
    ax.set_xticks(x, order)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("FT accuracy by region: ID test (light) vs OOD test (dark)", loc="left")
    ax.text(0, -0.15, "Seed mean of 3 FT runs per backbone. Regions sorted by DINOv2 FT drop (ID − OOD), "
            "largest first; 'Other' omitted.", transform=ax.transAxes, fontsize=9, color=INK2, va="top")
    _save(fig, out, "fig_region_both")
    plt.close(fig)
    return order


def _skipped_desc(sk: pd.DataFrame) -> str:
    if sk.empty:
        return "none"
    return "; ".join(f"{g} {g_.year.min()}–{g_.year.max()}, {len(g_)} years" if len(g_) > 1 else f"{g} {g_.year.iloc[0]}"
                     for g, g_ in sk.groupby("group"))


def fig_year_africa(yt: pd.DataFrame, out: Path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    years = np.arange(yt.year.min(), yt.year.max() + 1)
    ax.axvspan(2012.5, 2015.5, color="#f3f3f3", zorder=0, lw=0)
    ax.axvspan(2015.5, 2017.5, color="#e4e4e4", zorder=0, lw=0)
    ax.text(2014, 98, "OOD val", ha="center", va="top", fontsize=10, color=INK2)
    ax.text(2016.5, 98, "OOD test", ha="center", va="top", fontsize=10, color=INK2)
    ax.text(2007, 98, "ID (train years)", ha="center", va="top", fontsize=10, color=INK2)
    ends = {}
    for b in (DINO, CLIP):
        for grp, ls, fill in (("Elsewhere", "-", True), ("Africa", (0, (3.5, 2)), False)):
            g = yt[(yt.backbone == b) & (yt.group == grp)].set_index("year").reindex(years)
            y = np.where(g.plotted.fillna(False).astype(bool), g.acc, np.nan)
            ax.plot(years, y, color=COLOR[b], ls=ls, lw=2, zorder=3)
            ax.scatter(years, y, marker=MARKER[b], s=34, zorder=4, linewidths=1.4,
                       facecolors=COLOR[b] if fill else "white", edgecolors="white" if fill else COLOR[b])
            ends[(b, grp)] = y[~np.isnan(y)][-1]
    for grp in ("Elsewhere", "Africa"):
        yy = np.mean([ends[(b, grp)] for b in (DINO, CLIP)])
        ax.text(2017.45, yy, "Africa" if grp == "Africa" else "Other\nregions", fontsize=10.5, color=INK,
                va="center", ha="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[DINO], marker=MARKER[DINO], markeredgecolor="white", label=DINO),
               Line2D([], [], color=COLOR[CLIP], marker=MARKER[CLIP], markeredgecolor="white", label=CLIP),
               Line2D([], [], color=INK2, ls="-", label="other regions (filled)"),
               Line2D([], [], color=INK2, ls=(0, (3.5, 2)), label="Africa (hollow)")]
    ax.legend(handles=handles, loc="lower left", ncol=2, columnspacing=1.2, handlelength=2.2)
    ax.set_xlim(2001.5, 2017.5)
    ax.set_ylim(0, 100)
    ax.set_xticks(years[::1], [str(y) if (y % 2 == 0 or y >= 2013) else "" for y in years])
    ax.set_xlabel("Image year")
    ax.set_ylabel("FT accuracy (%)")
    ax.set_title("FT accuracy by year: Africa vs other regions", loc="left")
    skipped = yt[~yt.plotted & (yt.backbone == DINO)]
    ax.text(0, -0.17, f"Seed mean of 3 FT runs; all eval splits pooled by year. Points with < {MIN_YEAR_N} images "
            f"not plotted ({_skipped_desc(skipped)}).", transform=ax.transAxes, fontsize=9,
            color=INK2, va="top")
    _save(fig, out, "fig_year_africa")
    plt.close(fig)


# ------------------------------------------------------------------------------- summary
def _f(x, nd=1):
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def write_summary(out, table, align, align_max, dino_check_max, reg_order, diag, yt, extra):
    def row(b, m):
        return table[(table.backbone == b) & (table.method == m)].iloc[0]

    L = ["# Cross-backbone summary (CLIP ViT-B/16 vs DINOv2 ViT-B/14, FMoW-WILDS)", ""]
    L += ["Accuracy in %, seed mean ± std (3 seeds unless noted). ID = id_test, OOD = test. Worst region over OOD "
          "test excluding Other. WiSE α picked per seed by ID val on {0, .2, .4, .5, .6, .8, 1} for both "
          "backbones.", ""]
    L += [f"**Alignment check.** CLIP npz predictions were matched to metadata rows of each split sorted by idx. "
          f"Across {align.run.nunique()} CLIP runs × (4 split accuracies, worst region, worst year), the largest "
          f"difference from the teammate's per_run.csv is {align_max:.2e} points, and every worst-region name "
          f"matches. Linprobe: ID {_f(row(CLIP, 'LP').id_test, 2)}, OOD {_f(row(CLIP, 'LP').ood_test, 2)}, "
          f"worst region {row(CLIP, 'LP').worst_region_name} {_f(row(CLIP, 'LP').worst_region, 2)}; FT (ft_zs) "
          f"OOD mean {_f(row(CLIP, 'FT').ood_test, 2)}. DINOv2 numbers recomputed from preds match "
          f"kaggle_runs/final/analysis/wise.csv to {dino_check_max:.2e} points.", ""]
    L += ["| backbone | method | ID test | OOD test | worst region | worst year | ID−OOD gap | α (ID val) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        pm = (lambda c: f"{_f(r[c])} ± {_f(r[c + '_std'])}" if r.n_seeds > 1 else _f(r[c]))
        L.append(f"| {r.backbone.split()[0]} | {r.method}{'' if r.n_seeds > 1 else ' (1 run)'} | {pm('id_test')} | "
                 f"{pm('ood_test')} | {pm('worst_region')} ({r.worst_region_name}) | {pm('worst_year')} | "
                 f"{pm('id_ood_gap')} | {r.alpha_idval if isinstance(r.alpha_idval, str) else ''} |")
    L += [""]
    d = diag.set_index(["backbone", "method"])
    L += ["**Africa single-unit residential (OOD test).** % of SUR images predicted place_of_worship, Africa vs "
          "elsewhere: " + "; ".join(
              f"{b.split()[0]} {m} {_f(d.loc[(b, m), 'sur_to_pow_africa'])} vs {_f(d.loc[(b, m), 'sur_to_pow_elsewhere'])}"
              for b, m in d.index) + f". Train prior: {extra['train_pow_africa']:.1f}% of African train images are "
          f"place_of_worship (vs {extra['train_pow_else']:.1f}% elsewhere)." + (
              " Both frozen backbones' LPs send about half of African houses to place_of_worship, which supports "
              "the label-prior explanation over a CLIP-specific one."
              if min(d.loc[(DINO, 'LP'), 'sur_to_pow_africa'], d.loc[(CLIP, 'LP'), 'sur_to_pow_africa']) > 40
              else ""), ""]
    L += ["**Findings and surprises**", ""]
    L += [f"- {s}" for s in extra["notes"]]
    L += ["", "**Figure captions**", "",
          "- fig_wise_both: ID test vs OOD test, seed means. DINOv2 curve shows all 11 α (θ0 = LP, θ1 = LP-FT); "
          "CLIP curves use the 7-point grid. Diamonds are FT (hollow = CLIP from a random head, 1 seed). Grey "
          "line is ID = OOD.",
          f"- fig_region_both: FT, seed mean. Dark bar = OOD test, light bar behind = ID test. Regions in fixed "
          f"order, sorted by DINOv2 FT drop, largest first: {', '.join(reg_order)}. 'Other' dropped.",
          f"- fig_year_africa: FT, seed mean, all four eval splits pooled by year (ID years 2002–2012 = id_val + "
          f"id_test; 2013–15 = OOD val; 2016–17 = OOD test, shaded). Year × group cells with < {MIN_YEAR_N} images "
          f"are not plotted: {extra['skipped_years']}. See year_africa.csv (plotted, note columns).", ""]
    (out / "summary.md").write_text("\n".join(L))


# ------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dino_outputs", required=True)
    ap.add_argument("--dino_analysis", required=True)
    ap.add_argument("--clip_dir", required=True)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(a.data_dir)
    meta = load_metadata(data_dir)
    import json
    classes = json.loads((data_dir / "classes.json").read_text())

    clip, dino, dino_wise, clip_wise = build_runs(a, meta)

    # 1. alignment check first: stop if CLIP predictions do not reproduce the teammate's numbers
    align = alignment_check(clip, Path(a.clip_dir) / "results" / "per_run.csv")
    align.to_csv(out / "alignment_check.csv", index=False)
    align_max = float(align.abs_diff_pts.max())
    if not np.isfinite(align_max) or align_max > ALIGN_TOL_PTS:
        bad = align[align.abs_diff_pts > ALIGN_TOL_PTS]
        raise SystemExit(f"CLIP alignment check FAILED (max diff {align_max:.4f} pts):\n{bad.to_string()}")
    print(f"alignment check passed: {align.run.nunique()} CLIP runs, max |diff| = {align_max:.2e} pts")

    # DINOv2 sanity: recomputed WiSE metrics vs the existing analysis/wise.csv
    w = pd.read_csv(Path(a.dino_analysis) / "wise.csv")
    diffs = []
    for (s, alpha), r in dino_wise.items():
        ref = w[(w.wise_group == DINO_WISE[s]) & np.isclose(w.alpha, alpha)].iloc[0]
        sm = run_summary(r)
        for ours, theirs in (("id_test", "id_test_acc"), ("ood_test", "test_acc"), ("id_val", "id_val_acc"),
                             ("ood_val", "val_acc"), ("worst_region", "worst_region_ood")):
            diffs.append(abs(sm[ours] - 100 * ref[theirs]))
    dino_check_max = float(max(diffs))
    print(f"DINOv2 recompute vs wise.csv: max |diff| = {dino_check_max:.2e} pts")

    # 2. tables
    table, per_alpha_all = build_table(clip, dino, dino_wise, clip_wise)
    table.round(4).to_csv(out / "cross_backbone_table.csv", index=False)
    curves = wise_curves(per_alpha_all)
    curves.round(4).to_csv(out / "wise_curves.csv", index=False)
    reg = region_table(dino, clip)
    reg.round(4).to_csv(out / "region_both.csv", index=False)
    yt = year_table(dino, clip)
    yt.round(4).to_csv(out / "year_africa.csv", index=False)
    diag = africa_house_diag(dino, clip, classes)
    diag.round(4).to_csv(out / "africa_house_diag.csv", index=False)

    # 3. figures
    fig_wise_both(curves, table, out)
    reg_order = fig_region_both(reg, out)
    fig_year_africa(yt, out)

    # 4. summary + notes computed from the data
    tr = meta[meta.split == "train"]
    pow_i = classes.index(POW)
    afr = tr.region_name == "Africa"
    extra = dict(train_pow_africa=100 * float((tr[afr].y == pow_i).mean()),
                 train_pow_else=100 * float((tr[~afr].y == pow_i).mean()))
    sk = yt[~yt.plotted & (yt.backbone == DINO)]
    extra["skipped_years"] = ", ".join(f"{g} {y} (n={n})" for g, y, n in zip(sk.group, sk.year, sk.n)) or "none"

    def r_(b, m):
        return table[(table.backbone == b) & (table.method == m)].iloc[0]
    notes = []
    dft, cft, cfr = r_(DINO, "FT"), r_(CLIP, "FT"), r_(CLIP, "FT random head")
    notes.append(f"DINOv2 FT beats CLIP FT on OOD test by {dft.ood_test - cft.ood_test:+.1f} points "
                 f"({_f(dft.ood_test)} vs {_f(cft.ood_test)}) and on ID by {dft.id_test - cft.id_test:+.1f}. "
                 f"DINOv2 FT starts from a random head; the like-for-like CLIP run (ft_rand, 1 seed) is "
                 f"{_f(cfr.id_test)}/{_f(cfr.ood_test)}, so the head-matched OOD gap is "
                 f"{dft.ood_test - cfr.ood_test:+.1f}.")
    for b in (DINO, CLIP):
        lpft, ft = r_(b, "LP-FT"), r_(b, "FT")
        notes.append(f"{b.split()[0]}: LP-FT − FT on OOD = {lpft.ood_test - ft.ood_test:+.1f} "
                     f"(ID {lpft.id_test - ft.id_test:+.1f}).")
    for b in (DINO, CLIP):
        wl, lpft, ft = r_(b, "WiSE-LP"), r_(b, "LP-FT"), r_(b, "FT")
        notes.append(f"{b.split()[0]} WiSE-LP (α {wl.alpha_idval}): OOD {_f(wl.ood_test)} vs LP-FT "
                     f"{_f(lpft.ood_test)} ({wl.ood_test - lpft.ood_test:+.1f}) and FT {_f(ft.ood_test)} "
                     f"({wl.ood_test - ft.ood_test:+.1f}); OOD-val α {wl.alpha_oodval} gives OOD "
                     f"{_f(wl.ood_test_oodval)}.")
    # unrestricted DINOv2 alpha choice
    dpa = per_alpha_all[(DINO, "WiSE-LP")]
    full = {s: select_alpha(pa, "id_val", grid=tuple(pa)) for s, pa in dpa.items()}
    grid = {s: select_alpha(pa, "id_val") for s, pa in dpa.items()}
    if full != grid:
        fa = agg_seeds([dpa[s][full[s]] for s in dpa])
        notes.append(f"DINOv2 WiSE on the full 11-point grid would pick α {'/'.join(f'{full[s]:g}' for s in SEEDS)} "
                     f"(ID {_f(fa['id_test'])}, OOD {_f(fa['ood_test'])}); the CLIP-grid restriction picks "
                     f"{'/'.join(f'{grid[s]:g}' for s in SEEDS)}.")
    else:
        notes.append(f"DINOv2 WiSE: the full 11-point grid picks the same α per seed as the CLIP grid "
                     f"({'/'.join(f'{grid[s]:g}' for s in SEEDS)}).")
    zs = r_(CLIP, "WiSE-ZS")
    mt = pd.read_csv(Path(a.clip_dir) / "results" / "method_table.csv")
    mz = mt[mt.method.str.startswith("wise_zs")].iloc[0]
    ml = mt[mt.method.str.startswith("wise_lp")].iloc[0]
    notes.append(f"CLIP WiSE-ZS per-seed ID-val α = {zs.alpha_idval} (OOD {_f(zs.ood_test, 2)}). The teammate's "
                 f"method_table row '{mz.method}' (α chosen on the seed-mean ID val) has OOD "
                 f"{100 * mz.ood_test:.2f}, so this row differs from his by the selection rule only. WiSE-LP: ours "
                 f"{_f(r_(CLIP, 'WiSE-LP').ood_test, 2)} vs his '{ml.method}' {100 * ml.ood_test:.2f}.")
    rg = reg.set_index(["backbone", "region"])
    adapted = table[table.method != "Zero-shot"]
    worst = ("Africa is the worst OOD region for every adapted model on both backbones."
             if (adapted.worst_region_name == "Africa").all() else
             "Worst OOD region per adapted model: " + ", ".join(
                 f"{b.split()[0]} {m} {n}" for b, m, n in zip(adapted.backbone, adapted.method,
                                                            adapted.worst_region_name)) + ".")
    notes.append(worst + " FT drop ID→OOD in "
                 f"Africa: DINOv2 {rg.loc[(DINO, 'Africa'), 'drop']:.1f}, CLIP {rg.loc[(CLIP, 'Africa'), 'drop']:.1f}"
                 " points; next-largest drop: " + ", ".join(
                     f"{b.split()[0]} {rg.loc[b].drop(index='Africa')['drop'].idxmax()} "
                     f"{rg.loc[b].drop(index='Africa')['drop'].max():.1f}" for b in (DINO, CLIP)) + ".")
    ya = yt.set_index(["backbone", "group", "year"])
    notes.append("2017 FT accuracy, Africa vs other regions: " + "; ".join(
        f"{b.split()[0]} {ya.loc[(b, 'Africa', 2017), 'acc']:.1f} vs {ya.loc[(b, 'Elsewhere', 2017), 'acc']:.1f}"
        for b in (DINO, CLIP)) + ".")
    extra["notes"] = notes
    write_summary(out, table, align, align_max, dino_check_max, reg_order, diag, yt, extra)
    print(table[["backbone", "method", "n_seeds", "alpha_idval", "id_test", "ood_test", "worst_region",
                 "worst_region_name", "worst_year", "id_ood_gap"]].round(2).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
