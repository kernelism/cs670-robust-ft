"""Validate rft.wilds_eval against (1) WILDS' own evaluator as Parthav ran it, (2) rft.metrics.

  python scripts/validate_wilds_eval.py --data_dir ~/data/fmow/compact --clip_dir results/clip \
      --dino_run <main checkout>/kaggle_runs/final/outputs/ft_dinov2_vitb14_lr3e-05_s0 \
      --out results/satellite/wilds_eval_validation.csv

Old predictions are read here ONLY to validate the evaluator; nothing they produce feeds a new result.
Check 1: Parthav's CLIP npz preds -> rft.wilds_eval.evaluate (native) and evaluate_with_wilds (the wilds 2.0.1
         code, if installed) vs the "wilds" column of results/clip/results/crosscheck_wilds_eval.csv.
Check 2: the DINOv2 FT seed-0 run -> wilds_eval worst region / avg vs rft.metrics on every eval split.
Tolerance 0.01 points; exits nonzero on a miss.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rft import metrics as M  # noqa: E402
from rft import wilds_eval as W  # noqa: E402
from rft.cross_backbone import align_clip_split, split_meta  # noqa: E402
from rft.data import load_metadata  # noqa: E402
from rft.evaluate import read_preds  # noqa: E402
from rft.utils import resolve_data_dir  # noqa: E402

TOL_PTS = 0.01


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir")
    ap.add_argument("--clip_dir", default="results/clip")
    ap.add_argument("--dino_run", required=True)
    ap.add_argument("--out", default="results/satellite/wilds_eval_validation.csv")
    a = ap.parse_args(argv)
    meta = load_metadata(resolve_data_dir(a.data_dir))
    try:
        import wilds  # noqa: F401
        have_wilds = True
    except ImportError:
        have_wilds = False

    rows = []
    ref = pd.read_csv(Path(a.clip_dir) / "results" / "crosscheck_wilds_eval.csv")
    smeta = split_meta(meta)
    for (run, split), g in ref.groupby(["run", "split"], sort=False):
        d = align_clip_split(np.load(Path(a.clip_dir) / "preds" / f"{run}.npz")[split], smeta[split])
        p = d[["idx", "y", "pred"]]
        ours = W.evaluate(p, meta, split=split)
        lib = W.evaluate_with_wilds(p, meta) if have_wilds else {}
        for _, r in g.iterrows():
            row = dict(check="clip_vs_parthav_wilds_eval", run=run, split=split, metric=r.metric,
                       reference=100 * r.wilds, ours=100 * ours[r.metric])
            if have_wilds:
                row["wilds_pkg"] = 100 * lib[r.metric]
            rows.append(row)

    run = Path(a.dino_run)
    for split in W.EVAL_SPLITS:
        p = read_preds(run / f"preds_{split}.parquet")
        ours = W.evaluate(p, meta, split=split)
        d = M.attach_meta(p, meta)
        wr, wr_name = M.worst_group(d, "region_name")
        lib = W.evaluate_with_wilds(p, meta) if have_wilds else {}
        for metric, refv in (("acc_worst_region", wr), ("acc_avg", M.accuracy(d))):
            row = dict(check="dino_ft_s0_vs_rft_metrics", run=run.name, split=split, metric=metric,
                       reference=100 * refv, ours=100 * ours[metric])
            if have_wilds:
                row["wilds_pkg"] = 100 * lib[metric]
            rows.append(row)
        if W.worst_region_name(ours) != wr_name:
            raise SystemExit(f"{split}: worst region name {W.worst_region_name(ours)} != rft.metrics {wr_name}")

    df = pd.DataFrame(rows)
    df["abs_diff_pts"] = (df.ours - df.reference).abs()
    if have_wilds:
        df["abs_diff_wilds_pkg_pts"] = (df.wilds_pkg - df.reference).abs()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(a.out, index=False)
    diff_cols = [c for c in df.columns if c.startswith("abs_diff")]
    summ = df.groupby("check")[diff_cols].agg(["max", "size"])
    print(summ.to_string())
    for name in ("dino_ft_s0_vs_rft_metrics",):
        t = df[(df.check == name) & (df.split == "test")]
        print(t[["metric", "reference", "ours"] + (["wilds_pkg"] if have_wilds else [])].round(4).to_string(index=False))
    worst = float(df[diff_cols].max().max())
    print(f"max |diff| = {worst:.2e} points (tolerance {TOL_PTS}); wilds package used: {have_wilds}")
    if not worst < TOL_PTS:
        raise SystemExit("VALIDATION FAILED")
    print(f"OK -> {a.out}")


if __name__ == "__main__":
    main()
