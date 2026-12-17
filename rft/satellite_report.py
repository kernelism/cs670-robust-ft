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
  leaderboard.csv/.md      WILDS leaderboard rows + ours (rft.leaderboard); a run whose run.json input_size differs
                           from the backbone's default (rft.models.backbone_spec; e.g. lp_satlas_swinv2b_r512) is its
                           own row ("LP @512"); FT runs record their (default) input_size and stay plain FT/LP-FT
  skipped_runs.csv         runs not used, with the reason: a WiSE group (wise_*/a<alpha>/) whose grid
                           (configs/<bb>.yaml wise_alphas) is incomplete (an alpha without all eval preds +
                           wilds_eval.json), e.g. cut by a deadline; also printed and in the figure note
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
REMOTE_SENSING = frozenset({"dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m", "skyclip_vitl14",
                            "remoteclip_vitl14"})
WEB = frozenset({"dinov3_vitl16_web", "clip_vitl14", "dinov2_vitb14", "clip_vitb16"})
# Matched-recipe backbones: their random-head FT must run without feat_norm (configs: ft_feat_norm: false)
MATCHED_RECIPE = frozenset({"dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m",
                            "clip_vitl14", "skyclip_vitl14", "remoteclip_vitl14"})
# Categorical slots 1 and 2 of the validated palette (same as rft.cross_backbone); grey for unknown keys.
FAMILY_COLOR = {"web": "#257de0", "remote sensing": "#f47230", "other": "#8a8a8a"}
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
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
    info = [_run_json(d) for d in runs.dir]
    bad = [r for r, i in zip(runs.itertuples(), info) if r.method == "ft" and r.backbone in MATCHED_RECIPE
           and bool(i.get("feat_norm", False))]
    if bad:
        raise SystemExit("refusing to report random-head FT runs of matched-recipe backbones trained with feat_norm=true "
                         "(loss stuck near ln 62 at lr 3e-5; the fixed runs are named ..._nfn): "
                         + ", ".join(r.run for r in bad) + ". Remove them from --outputs, e.g. rm -r "
                         + " ".join(r.dir for r in bad))
    # the Africa fix (--loss_weights region_class) is its own method, never averaged into plain FT
    rw = [i.get("loss_weights", "none") == "region_class" for i in info]
    runs.loc[rw, "method"] = runs.loc[rw, "method"] + "_rwrc"
    # an input-size override (rft.linear_probe --input_size, e.g. Satlas LP @512) is its own method too ("lp_r512"),
    # so the main scatter keeps the backbone's default-size LP point. finetune records input_size on every run, so
    # only a size that differs from the backbone's default counts as an override.
    runs["method"] = runs["method"] + [_size_suffix(r.run, r.backbone, i) for r, i in zip(runs.itertuples(), info)]
    runs, skipped = drop_incomplete_wise(runs)
    return runs.reset_index(drop=True), skipped


def _size_suffix(run: str, backbone: str, info: dict) -> str:
    n = info.get("input_size")
    if n is None:
        return ""
    from .models import BACKBONES, backbone_spec

    if backbone not in BACKBONES:
        raise SystemExit(f"{run}: run.json input_size={n} for unknown backbone {backbone!r} (no default to compare)")
    return "" if int(n) == int(backbone_spec(backbone)["input_size"]) else f"_r{int(n)}"


def wise_grid(backbone: str) -> list[float]:
    """The alpha grid the pipeline runs for this backbone (as rft.wise / rft.kaggle_stages): configs/<bb>.yaml
    wise_alphas, else rft.wise.ALPHAS."""
    from .utils import load_yaml
    from .wise import ALPHAS

    p = CONFIGS / f"{backbone}.yaml"
    cfg = load_yaml(p) if p.exists() else {}
    return [float(a) for a in (cfg.get("wise_alphas") or ALPHAS)]


def _has_preds(splits: str) -> bool:
    return set(W.EVAL_SPLITS) <= set(splits.split(","))


def _has_wilds_eval(run_dir) -> bool:
    """A wilds_eval.json covering every eval split (the pipeline's done-marker for a WiSE alpha)."""
    try:
        return set(W.EVAL_SPLITS) <= set(json.loads((Path(run_dir) / "wilds_eval.json").read_text()))
    except (OSError, ValueError):
        return False


def drop_incomplete_wise(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A WiSE group (wise_*/a<alpha>/) is used only if every alpha of the backbone's grid is complete; otherwise all
    of its alphas are dropped (an alpha picked from a deadline-cut grid is not the id_val choice) and the group is
    returned in `skipped` (run, backbone, method, reason) with the missing alphas. Complete = preds for every eval
    split and a wilds_eval.json covering them."""
    wise = runs.method.isin(A.WISE_METHODS)
    group = runs.wise_group.where(runs.wise_group.notna() & (runs.wise_group != ""),
                                  runs.run.str.rsplit("/", n=1).str[0])
    drop, rows = pd.Series(False, index=runs.index), []
    for g, idx in runs[wise].groupby(group[wise], sort=True).groups.items():
        r = runs.loc[idx]
        preds = {round(float(a), 4): d for a, d, sp in zip(r.alpha, r.dir, r.splits) if _has_preds(sp)}
        bb = r.backbone.iloc[0]
        grid = wise_grid(bb)
        missing = [a for a in grid if round(a, 4) not in preds]
        no_eval = [a for a in grid if round(a, 4) in preds and not _has_wilds_eval(preds[round(a, 4)])]
        if missing or no_eval:
            drop[idx] = True
            fmt = lambda xs: "/".join(f"{a:g}" for a in xs)
            why = ([f"missing α={fmt(missing)}"] if missing else []) + \
                  ([f"no wilds_eval.json for α={fmt(no_eval)}"] if no_eval else [])
            rows.append(dict(run=g, backbone=bb, method=r.method.iloc[0],
                             reason="incomplete WiSE grid: " + "; ".join(why)))
    return runs[~drop], pd.DataFrame(rows, columns=["run", "backbone", "method", "reason"])


def _run_json(d) -> dict:
    p = Path(d) / "run.json"
    return json.loads(p.read_text()) if p.exists() else {}


def wilds_run_metrics(summary: pd.DataFrame, meta, cache: A.PredCache, tol: float = 1e-9) -> pd.DataFrame:
    rows = []
    for r in summary.itertuples():
        for split in W.EVAL_SPLITS:
            d = cache.get(r.dir, split)
            if d is None:
                continue
            res = W.evaluate(d[["idx", "y", "pred"]], meta, split=split)  # refuses partial splits
            rows.append(dict(run=r.run, split=split, acc_avg=res["acc_avg"], acc_worst_region=res["acc_worst_region"],
                             worst_region_name=W.worst_region_name(res), acc_worst_year=res["acc_worst_year"]))
            if split == "test" and abs(res["acc_worst_region"] - r.worst_region_ood) > tol:
                raise SystemExit(f"{r.run}: WILDS worst region {res['acc_worst_region']} != rft.metrics "
                                 f"{r.worst_region_ood}")
    return pd.DataFrame(rows)


def selected_wilds(selected: pd.DataFrame, wruns: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Plain-labelled selected rows (rft.analysis), with official metrics as seed mean/std over the chosen runs.
    id_val_avg_seed0 = id_val acc of the lowest-seed chosen run (the selection signal, as in analysis._pick_lr)."""
    w = wruns.set_index(["run", "split"])
    seed_of = summary.set_index("run").seed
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
        first = min(runs, key=lambda x: seed_of[x])
        out["selected_on_seed"] = int(seed_of[first])
        out["id_val_avg_seed0"] = 100 * w.loc[(first, "id_val"), "acc_avg"] if (first, "id_val") in w.index else np.nan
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
        missing = [lab for x, lab in (("lp", "LP"), ("ft", "FT")) if x not in m.index]
        if not any(x in m.index for x in ROBUST):
            missing.append("LP-FT/WiSE")
        if missing:  # listed in the CSV, the figure note and stdout; never dropped silently
            rows.append(dict(backbone=bb, label=LB.BACKBONE_LABELS.get(bb, bb), family=family(bb),
                             old_recipe=bb in LB.OLD_RECIPE_BACKBONES, skipped="no " + ", ".join(missing)))
            continue
        cands = [x for x in ROBUST if x in m.index]
        # chosen on the lowest-seed id_val (same rule as analysis._pick_lr), so seed counts cannot tilt it
        best = max(cands, key=lambda x: (m.loc[x, "id_val_avg_seed0"], -cands.index(x)))  # ties -> LP-FT
        lp, ft, rb = m.loc["lp"], m.loc["ft"], m.loc[best]
        rows.append(dict(
            backbone=bb, label=LB.BACKBONE_LABELS.get(bb, bb), family=family(bb),
            old_recipe=bb in LB.OLD_RECIPE_BACKBONES, skipped="",
            lp_ood_avg=lp.ood_avg, lp_worst_region=lp.worst_region, ft_ood_avg=ft.ood_avg,
            ft_worst_region=ft.worst_region, ft_n_seeds=int(ft.n_seeds),
            robust_method=best, robust_alpha=rb.alpha, robust_n_seeds=int(rb.n_seeds),
            robust_id_val_avg_seed0=rb.id_val_avg_seed0, robust_id_val_avg=rb.id_val_avg, robust_ood_avg=rb.ood_avg, robust_worst_region=rb.worst_region,
            gain_ood_avg=rb.ood_avg - ft.ood_avg, gain_worst_region=rb.worst_region - ft.worst_region,
            **{f"gain_ood_avg_{x}": m.loc[x, "ood_avg"] - ft.ood_avg for x in cands},
            gain_ood_avg_max_on_test=max(m.loc[x, "ood_avg"] for x in cands) - ft.ood_avg))
    sc = pd.DataFrame(rows)
    if not sc.empty:
        sc["skipped"] = sc["skipped"].fillna("")
    return sc


def fig_main(sc_all: pd.DataFrame, out: Path, skipped_runs: pd.DataFrame | None = None):
    from matplotlib.lines import Line2D

    from .cross_backbone import INK, INK2, _plt, _save
    sc = sc_all[sc_all.skipped == ""]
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
    note = ("Robust FT = LP-FT or WiSE-FT (α on ID val), whichever has the higher seed-0 ID val accuracy; "
            "values are seed means. Official WILDS evaluator.")
    skipped = sc_all[sc_all.skipped != ""]
    if len(skipped):
        note += "\nNot plotted: " + "; ".join(f"{r.label} ({r.skipped})" for r in skipped.itertuples()) + "."
    if skipped_runs is not None and len(skipped_runs):
        note += "\nNot used: " + "; ".join(f"{r.run} ({r.reason})" for r in skipped_runs.itertuples()) + "."
    fig.text(0.01, -0.03, note, fontsize=9, color=INK2, va="top")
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
    for r in sel[(sel.train_subset == 0) & (sel.lora_rank == 0)].itertuples():  # same settings as the leaderboard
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
NO_ROUND = ("lr",)


def _round(df: pd.DataFrame, nd: int = 4) -> pd.DataFrame:
    """Round metric columns only; lr (3e-5) and other tiny hyperparameters keep full precision."""
    cols = [c for c in df.columns if c not in NO_ROUND and pd.api.types.is_float_dtype(df[c])]
    return df.round({c: nd for c in cols})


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
    runs, skipped_runs = discover(a.outputs, a.include_incomplete)
    skipped_runs.to_csv(out / "skipped_runs.csv", index=False)
    summary = A.summarize(runs, meta, a.n_boot, cache)
    selected = A.select(summary)
    wruns = wilds_run_metrics(summary, meta, cache)
    wruns.to_csv(out / "wilds_eval_runs.csv", index=False)
    sel = selected_wilds(selected, wruns, summary)
    _round(sel).to_csv(out / "selected_wilds.csv", index=False)

    full = sel[(sel.train_subset == 0) & (sel.lora_rank == 0)]
    board = LB.build(full[["backbone", "method", "n_seeds", "worst_region", "worst_region_std", "ood_avg",
                           "ood_avg_std", "alpha"]])
    _round(board).to_csv(out / "leaderboard.csv", index=False)
    (out / "leaderboard.md").write_text(LB.to_markdown(board))

    sc = main_scatter(sel)
    _round(sc).to_csv(out / "main_scatter.csv", index=False)
    if not sc.empty and (sc.skipped == "").any():
        fig_main(sc, out, skipped_runs)

    tables = A.drift_tables(A.representatives(selected), meta, classes, cache, n_boot=a.n_boot)
    for name in DRIFT_TABLES:
        tables[name].to_csv(out / f"{name}.csv", index=False)
    _round(africa_table(sel, summary, cache, classes)).to_csv(out / "africa_sur_pow.csv", index=False)

    print(f"{len(summary)} runs, {len(sel)} selected rows -> {out}")
    if not sc.empty:
        ok = sc[sc.skipped == ""]
        if len(ok):
            print(ok[["label", "lp_ood_avg", "robust_method", "gain_ood_avg", "lp_worst_region",
                      "gain_worst_region"]].round(2).to_string(index=False))
        for r in sc[sc.skipped != ""].itertuples():
            print(f"main figure: skipped {r.backbone} ({r.skipped})")
    for r in skipped_runs.itertuples():
        print(f"not used: {r.run} ({r.reason})")


if __name__ == "__main__":
    main()
