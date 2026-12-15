"""Satellite-backbones report: official-WILDS numbers per run, leaderboard, main figure, per-backbone tables.

  python -m rft.satellite_report --outputs outputs [--outputs <more outputs>] --data_dir ~/data/fmow/compact \
      --out results/satellite

Inputs: <outputs>/<run>/preds_<split>.parquet + run.json (the rft layout). Selection follows rft.analysis
(lr on seed-0 id_val, all seeds at that lr; WiSE alpha per seed on id_val); every reported number is then
computed with rft.wilds_eval (FMoWDataset.eval semantics) and averaged over the chosen seeds. Worst region is
cross-checked against rft.metrics for every run (stops on a mismatch).

Outputs in --out:
  wilds_eval_runs.csv      every run x eval split: acc_avg, acc_worst_region (+ name), acc_worst_year
  selected_wilds.csv       per (backbone, method): seed mean/std of the official metrics, in %
  leaderboard.csv/.md      WILDS leaderboard rows + ours (rft.leaderboard)
  main_scatter.csv         per backbone: x = LP OOD test acc, y = robust FT minus FT; robust = LP-FT or WiSE
                           (alpha on id_val), whichever has the higher id_val acc. The OOD-test oracle
                           (max of the two on test) is a reported column, never plotted.
  fig_pretrain_vs_gain.{png,pdf}  left: OOD avg; right: worst region
  per_region/per_year/per_class_drop/class_region/worst_region_classes/shift_decomposition/confusion_growth.csv
                           rft.analysis drift tables, one representative run per (backbone, method)
  africa_sur_pow.csv       Africa single-unit residential -> place_of_worship rate, OOD test, seed mean
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import leaderboard as LB
from . import wilds_eval as W
from .data import load_metadata
from .utils import resolve_data_dir

ROBUST = ("lpft", "wise")
SUR, POW = "single-unit_residential", "place_of_worship"
REMOTE_SENSING = frozenset({"dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m", "skyclip_vitl14"})
WEB = frozenset({"dinov3_vitl16_web", "clip_vitl14", "dinov2_vitb14", "clip_vitb16"})
# Categorical slots 1 and 2 of the validated palette (same as rft.cross_backbone); grey for unknown keys.
FAMILY_COLOR = {"web": "#257de0", "remote sensing": "#f47230", "other": "#8a8a8a"}
DRIFT_TABLES = ("per_region", "per_year", "per_class_drop", "class_region", "worst_region_classes",
                "shift_decomposition", "confusion_growth")


def family(backbone: str) -> str:
    return "remote sensing" if backbone in REMOTE_SENSING else "web" if backbone in WEB else "other"


# ------------------------------------------------------------------------------- per-run official metrics
def discover(outputs_dirs, include_incomplete=False) -> pd.DataFrame:
    runs = pd.concat([A.discover_runs(d) for d in outputs_dirs], ignore_index=True)
    if runs.empty:
        raise SystemExit(f"no preds_*.parquet under {outputs_dirs}")
    if not include_incomplete:
        runs = runs[runs.status != "incomplete"].reset_index(drop=True)
    dup = runs.run[runs.run.duplicated()]
    if len(dup):
        raise SystemExit(f"run names repeat across --outputs: {sorted(set(dup))}")
    return runs


def wilds_run_metrics(summary: pd.DataFrame, meta, cache: A.PredCache, tol: float = 1e-9) -> pd.DataFrame:
    rows = []
    for r in summary.itertuples():
        for split in W.EVAL_SPLITS:
            d = cache.get(r.dir, split)
            if d is None:
                continue
            res = W.evaluate(d[["idx", "y", "pred"]], meta)
            rows.append(dict(run=r.run, split=split, acc_avg=res["acc_avg"], acc_worst_region=res["acc_worst_region"],
                             worst_region_name=W.worst_region_name(res), acc_worst_year=res["acc_worst_year"]))
            if split == "test" and abs(res["acc_worst_region"] - r.worst_region_ood) > tol:
                raise SystemExit(f"{r.run}: WILDS worst region {res['acc_worst_region']} != rft.metrics "
                                 f"{r.worst_region_ood}")
    return pd.DataFrame(rows)


def selected_wilds(selected: pd.DataFrame, wruns: pd.DataFrame) -> pd.DataFrame:
    """Plain-labelled selected rows (rft.analysis), with official metrics as seed mean/std over the chosen runs."""
    w = wruns.set_index(["run", "split"])
    plain = selected[~selected.method.str.contains(r"\[", regex=True)]
    rows = []
    for r in plain.itertuples():
        runs = r.chosen_runs.split(";")
        out = dict(backbone=r.backbone, train_subset=r.train_subset, lora_rank=r.lora_rank, method=r.method,
                   n_seeds=len(runs), lr=r.lr, chosen_runs=r.chosen_runs,
                   alpha=str(r.alpha).replace(",", "/") if r.method in A.WISE_METHODS else "")
        for split, col, name in (("test", "acc_avg", "ood_avg"), ("test", "acc_worst_region", "worst_region"),
                                 ("test", "acc_worst_year", "worst_year"), ("id_test", "acc_avg", "id_test_avg"),
                                 ("id_val", "acc_avg", "id_val_avg"), ("val", "acc_avg", "ood_val_avg")):
            v = np.array([100 * w.loc[(x, split), col] for x in runs if (x, split) in w.index])
            out[name] = float(v.mean()) if len(v) else np.nan
            out[f"{name}_std"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        names = [w.loc[(x, "test"), "worst_region_name"] for x in runs if (x, "test") in w.index]
        out["worst_region_name"] = "/".join(sorted(set(names)))
        rows.append(out)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- main figure data
def main_scatter(sel: pd.DataFrame) -> pd.DataFrame:
    full = sel[(sel.train_subset == 0) & (sel.lora_rank == 0)]
    rows = []
    for bb, g in full.groupby("backbone", sort=False):
        m = g.set_index("method")
        if "lp" not in m.index or "ft" not in m.index or not any(x in m.index for x in ROBUST):
            continue
        cands = [x for x in ROBUST if x in m.index]
        best = max(cands, key=lambda x: (m.loc[x, "id_val_avg"], -cands.index(x)))  # ties -> LP-FT
        lp, ft, rb = m.loc["lp"], m.loc["ft"], m.loc[best]
        rows.append(dict(
            backbone=bb, label=LB.BACKBONE_LABELS.get(bb, bb), family=family(bb),
            old_recipe=bb in LB.OLD_RECIPE_BACKBONES,
            lp_ood_avg=lp.ood_avg, lp_worst_region=lp.worst_region, ft_ood_avg=ft.ood_avg,
            ft_worst_region=ft.worst_region, ft_n_seeds=int(ft.n_seeds),
            robust_method=best, robust_alpha=rb.alpha, robust_n_seeds=int(rb.n_seeds),
            robust_id_val_avg=rb.id_val_avg, robust_ood_avg=rb.ood_avg, robust_worst_region=rb.worst_region,
            gain_ood_avg=rb.ood_avg - ft.ood_avg, gain_worst_region=rb.worst_region - ft.worst_region,
            **{f"gain_ood_avg_{x}": m.loc[x, "ood_avg"] - ft.ood_avg for x in cands},
            gain_ood_avg_max_on_test=max(m.loc[x, "ood_avg"] for x in cands) - ft.ood_avg))
    return pd.DataFrame(rows)


def fig_main(sc: pd.DataFrame, out: Path):
    from matplotlib.lines import Line2D

    from .cross_backbone import INK, INK2, _plt, _save
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    panels = (("lp_ood_avg", "gain_ood_avg", "LP OOD test accuracy (%)", "OOD test acc: robust FT − FT (pts; 0 = no gain)",
               "Average OOD test accuracy"),
              ("lp_worst_region", "gain_worst_region", "LP OOD worst-region accuracy (%)",
               "worst-region acc: robust FT − FT (pts; 0 = no gain)", "Worst region (Other excluded)"))
    for ax, (xc, yc, xl, yl, title) in zip(axes, panels):
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        for r in sc.itertuples():
            c = FAMILY_COLOR[r.family]
            ax.scatter([getattr(r, xc)], [getattr(r, yc)], s=80, marker="o", zorder=3, linewidths=1.8,
                       facecolors="white" if r.old_recipe else c, edgecolors=c if r.old_recipe else "white")
            tag = {"lpft": "LP-FT", "wise": "WiSE"}[r.robust_method]
            ax.annotate(f"{r.label} ({tag})", (getattr(r, xc), getattr(r, yc)), xytext=(6, 5),
                        textcoords="offset points", fontsize=9.5, color=INK)
        lo, hi = ax.get_ylim()
        span = max(abs(lo), abs(hi), 1.0) * 1.15
        ax.set_ylim(-span, span)
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 + 0.45 * (x1 - x0))  # room for the direct labels on the right of each point
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left")
    fams = [f for f in ("web", "remote sensing", "other") if (sc.family == f).any()]
    handles = [Line2D([], [], ls="", marker="o", ms=8, markerfacecolor=FAMILY_COLOR[f], markeredgecolor="white",
                      label=f"{f} pretraining" if f != "other" else "other") for f in fams]
    if sc.old_recipe.any():
        handles.append(Line2D([], [], ls="", marker="o", ms=8, markerfacecolor="white", markeredgecolor=INK2,
                              markeredgewidth=1.8, label="old recipe (first-round ViT-B)"))
    fig.suptitle("Frozen-feature quality vs robust fine-tuning gain, one point per backbone", x=0.01, y=0.99,
                 ha="left", fontsize=13, color=INK)
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), bbox_to_anchor=(0.0, 0.94))
    fig.text(0.01, -0.03, "Robust FT = LP-FT or WiSE-FT (α on ID val), whichever has the higher ID val accuracy; "
             "FT = seed mean. Official WILDS evaluator.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, out, "fig_pretrain_vs_gain")
    plt.close(fig)


# ------------------------------------------------------------------------------- Africa diagnostic
def sur_pow_rates(test_df: pd.DataFrame, classes) -> dict | None:
    """% of single-unit residential OOD test images predicted SUR / place_of_worship, Africa vs elsewhere."""
    if classes is None or SUR not in classes or POW not in classes:
        return None
    sur, pow_ = classes.index(SUR), classes.index(POW)
    d = test_df[test_df.y == sur]
    r = {}
    for grp, mask in (("africa", d.region_name == "Africa"), ("elsewhere", d.region_name != "Africa")):
        x = d[mask]
        r[f"n_sur_{grp}"] = len(x)
        r[f"sur_acc_{grp}"] = 100 * float((x.pred == sur).mean()) if len(x) else np.nan
        r[f"sur_to_pow_{grp}"] = 100 * float((x.pred == pow_).mean()) if len(x) else np.nan
    return r


def africa_table(sel: pd.DataFrame, summary: pd.DataFrame, cache: A.PredCache, classes) -> pd.DataFrame:
    dirs = summary.set_index("run").dir
    rows = []
    for r in sel.itertuples():
        per = [sur_pow_rates(cache.get(dirs[x], "test"), classes) for x in r.chosen_runs.split(";")
               if cache.get(dirs[x], "test") is not None]
        per = [p for p in per if p is not None]
        if not per:
            continue
        p = pd.DataFrame(per)
        row = dict(backbone=r.backbone, method=r.method, n_seeds=len(p),
                   n_sur_africa=int(p.n_sur_africa.iloc[0]), n_sur_elsewhere=int(p.n_sur_elsewhere.iloc[0]))
        for c in ("sur_acc_africa", "sur_acc_elsewhere", "sur_to_pow_africa", "sur_to_pow_elsewhere"):
            row[c] = float(p[c].mean())
            row[f"{c}_std"] = float(p[c].std(ddof=1)) if len(p) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", action="append", required=True)
    ap.add_argument("--data_dir")
    ap.add_argument("--out", default="results/satellite")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--include_incomplete", action="store_true")
    a = ap.parse_args(argv)
    data_dir = resolve_data_dir(a.data_dir)
    meta = load_metadata(data_dir)
    cpath = data_dir / "classes.json"
    classes = json.loads(cpath.read_text()) if cpath.exists() else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cache = A.PredCache(meta)
    runs = discover(a.outputs, a.include_incomplete)
    summary = A.summarize(runs, meta, a.n_boot, cache)
    selected = A.select(summary)
    wruns = wilds_run_metrics(summary, meta, cache)
    wruns.to_csv(out / "wilds_eval_runs.csv", index=False)
    sel = selected_wilds(selected, wruns)
    sel.round(4).to_csv(out / "selected_wilds.csv", index=False)

    full = sel[(sel.train_subset == 0) & (sel.lora_rank == 0)]
    board = LB.build(full[["backbone", "method", "n_seeds", "worst_region", "worst_region_std", "ood_avg",
                           "ood_avg_std", "alpha"]])
    board.round(4).to_csv(out / "leaderboard.csv", index=False)
    (out / "leaderboard.md").write_text(LB.to_markdown(board))

    sc = main_scatter(sel)
    sc.round(4).to_csv(out / "main_scatter.csv", index=False)
    if not sc.empty:
        fig_main(sc, out)

    tables = A.drift_tables(A.representatives(selected), meta, classes, cache, n_boot=a.n_boot)
    for name in DRIFT_TABLES:
        tables[name].to_csv(out / f"{name}.csv", index=False)
    africa_table(sel, summary, cache, classes).round(4).to_csv(out / "africa_sur_pow.csv", index=False)

    print(f"{len(summary)} runs, {len(sel)} selected rows -> {out}")
    if not sc.empty:
        print(sc[["label", "lp_ood_avg", "robust_method", "gain_ood_avg", "lp_worst_region",
                  "gain_worst_region"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
