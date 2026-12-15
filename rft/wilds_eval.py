"""The official WILDS FMoW evaluator (`wilds.datasets.fmow_dataset.FMoWDataset.eval`, wilds 2.0.1) on our preds.

  python -m rft.wilds_eval --data_dir ~/data/fmow/compact outputs/<run> [outputs/<run2> ...]
      -> writes <run>/wilds_eval.json: {split: results} for every preds_<split>.parquet in the run dir

`evaluate` reimplements FMoWDataset.eval in numpy/pandas so it runs without the `wilds` package or the raw
dataset (Kaggle). Semantics, all copied from wilds 2.0.1:
  - acc_avg: accuracy over all examples.
  - per year (CombinatorialGrouper on `year` = calendar year - 2002, groups 2002..2017): acc_year:<yyyy>,
    count_year:<yyyy>; empty groups get acc 0.0 and count 0. acc_worst_year = min over non-empty years.
  - per region (CombinatorialGrouper on WILDS's region id; names in WILDS's metadata_map order, see REGIONS):
    acc_region:<name>, count_region:<name>. acc_worst_region = min over non-empty regions whose name does
    not contain "Other".
Our metadata.parquet carries WILDS's own region id and calendar year (scripts/prepare_fmow.py checked both
against FMoWDataset row by row), so no remapping is needed; `evaluate` still checks region id <-> name.

`evaluate_with_wilds` runs the real FMoWDataset.eval code (needs `pip install wilds==2.0.1 --no-deps`) on a
dataset object built from metadata.parquet instead of the raw csvs. It patches what Parthav patched for his
`clip_fmow.py crosscheck`: torch_scatter's scatter-mean (replaced by an index_add_ mean with the same
empty-group -> 0 behaviour) when torch_scatter is missing; the pandas-2 timestamp fix is not needed because
FMoWDataset.__init__ (which parses timestamps) is never called. pytz, imported at module level by
fmow_dataset.py and used only in __init__, is stubbed if absent. Tests check evaluate == evaluate_with_wilds.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ("Asia", "Europe", "Africa", "Americas", "Oceania", "Other")  # WILDS metadata_map['region'] order
YEARS = tuple(range(2002, 2018))  # WILDS metadata_map['year']
EVAL_SPLITS = ("id_val", "id_test", "val", "test")


def _join(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """preds (idx, pred[, y]) joined with metadata; checks labels, region id <-> name and years."""
    p = preds[["idx", "pred"] + (["y"] if "y" in preds.columns else [])].rename(columns={"y": "y_file"})
    m = meta[["idx", "y", "region", "region_name", "year"]]
    d = p.merge(m, on="idx", how="left", validate="one_to_one")
    if d["y"].isna().any():
        raise ValueError(f"{int(d['y'].isna().sum())} prediction idx not in metadata")
    if "y_file" in d and not np.array_equal(d["y_file"].to_numpy(), d["y"].to_numpy()):
        raise ValueError("label column of the predictions disagrees with metadata")
    region = d["region"].astype(int).to_numpy()
    if region.min() < 0 or region.max() >= len(REGIONS) or \
            not np.array_equal(np.asarray(REGIONS, dtype=object)[region], d["region_name"].to_numpy(dtype=object)):
        raise ValueError("metadata region id does not match WILDS's region names")
    year = d["year"].astype(int).to_numpy()
    if year.min() < YEARS[0] or year.max() > YEARS[-1]:
        raise ValueError("year outside WILDS's 2002-2017 range")
    return pd.DataFrame({"y": d["y"].astype(int).to_numpy(), "pred": d["pred"].astype(int).to_numpy(),
                         "region": region, "year": year})


def _groups(correct: np.ndarray, g: np.ndarray, values, names, field: str, out: dict) -> list:
    nonempty = []
    for v, name in zip(values, names):
        mask = g == v
        n = int(mask.sum())
        acc = float(correct[mask].mean()) if n else 0.0
        out[f"acc_{field}:{name}"] = acc
        out[f"count_{field}:{name}"] = float(n)
        if n:
            nonempty.append((name, acc))
    return nonempty


def check_split_complete(preds: pd.DataFrame, meta: pd.DataFrame, split: str) -> None:
    """Official numbers need the whole split: the preds' idx set must equal the split's idx set in metadata."""
    want = set(meta.loc[meta["split"] == split, "idx"].astype(int))
    got = preds["idx"].astype(int)
    if got.duplicated().any() or set(got) != want:
        raise ValueError(f"{split}: predictions cover {got.nunique()} idx, the split has {len(want)} "
                         f"({len(want - set(got))} missing, {len(set(got) - want)} not in {split}); "
                         "subset/smoke outputs cannot give official WILDS numbers")


def evaluate(preds: pd.DataFrame, meta: pd.DataFrame, split: str | None = None) -> dict:
    """FMoWDataset.eval results dict (keys and values as WILDS returns them) for one split's predictions.
    With `split`, first refuse predictions that do not cover exactly that split (check_split_complete)."""
    if split is not None:
        check_split_complete(preds, meta, split)
    d = _join(preds, meta)
    correct = (d["y"].to_numpy() == d["pred"].to_numpy()).astype(np.float64)
    out = {"acc_avg": float(correct.mean()) if len(correct) else 0.0}
    years = _groups(correct, d["year"].to_numpy(), YEARS, YEARS, "year", out)
    out["acc_worst_year"] = min((a for _, a in years), default=0.0)
    regions = _groups(correct, d["region"].to_numpy(), range(len(REGIONS)), REGIONS, "region", out)
    out["acc_worst_region"] = min((a for n, a in regions if "Other" not in n), default=0.0)
    return out


def worst_region_name(results: dict) -> str | None:
    cands = [(results[f"acc_region:{n}"], n) for n in REGIONS
             if "Other" not in n and results.get(f"count_region:{n}", 0) > 0]
    return min(cands)[1] if cands else None


# ------------------------------------------------------------------------------- reference: the real wilds code
def _wilds_dataset(meta: pd.DataFrame):
    try:
        import pytz  # noqa: F401
    except ImportError:
        sys.modules.setdefault("pytz", types.ModuleType("pytz"))  # only FMoWDataset.__init__ uses it
    import importlib.util

    import torch
    import wilds.common.metrics.metric as wm
    import wilds.common.utils as wu
    from wilds.common.grouper import CombinatorialGrouper
    from wilds.datasets.fmow_dataset import FMoWDataset

    if importlib.util.find_spec("torch_scatter") is None:
        def _avg_over_groups(v, g, n_groups):
            cnt = wu.get_counts(g, n_groups)
            s = torch.zeros(n_groups, dtype=v.dtype, device=v.device).index_add_(0, g, v)
            return s / cnt.clamp(min=1).to(v.dtype), cnt
        wu.avg_over_groups = wm.avg_over_groups = _avg_over_groups

    ds = FMoWDataset.__new__(FMoWDataset)
    ds._metadata_fields = ["region", "year", "y"]
    ds._metadata_map = {"region": list(REGIONS), "year": list(YEARS)}
    arr = np.stack([meta["region"].astype(int), meta["year"].astype(int) - YEARS[0], meta["y"].astype(int)], 1)
    ds._metadata_array = torch.from_numpy(arr).long()
    ds._eval_groupers = {"year": CombinatorialGrouper(dataset=ds, groupby_fields=["year"]),
                         "region": CombinatorialGrouper(dataset=ds, groupby_fields=["region"])}
    return ds


def evaluate_with_wilds(preds: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """Same as `evaluate`, computed by wilds 2.0.1's FMoWDataset.eval itself. `meta` should be the full
    metadata (the groupers' cardinality comes from it, as from the full dataset in WILDS)."""
    import torch
    ds = _wilds_dataset(meta)
    d = _join(preds, meta)
    md = torch.tensor(np.stack([d.region, d.year - YEARS[0], d.y], 1), dtype=torch.long)
    res, _ = ds.eval(torch.tensor(d.pred.to_numpy()), torch.tensor(d.y.to_numpy()), md)
    return {k: float(v) for k, v in res.items()}


# ------------------------------------------------------------------------------- runs
def evaluate_run(run_dir, meta: pd.DataFrame) -> dict:
    from .evaluate import read_preds
    out = {}
    for split in EVAL_SPLITS:
        p = Path(run_dir) / f"preds_{split}.parquet"
        if p.exists():
            out[split] = evaluate(read_preds(p), meta, split=split)
    return out


def main(argv=None):
    from .data import load_metadata
    from .utils import resolve_data_dir, write_json
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--data_dir")
    a = ap.parse_args(argv)
    meta = load_metadata(resolve_data_dir(a.data_dir))
    for rd in a.run_dirs:
        res = evaluate_run(rd, meta)
        if not res:
            raise SystemExit(f"{rd}: no preds_<split>.parquet")
        write_json(res, Path(rd) / "wilds_eval.json")
        t = res.get("test")
        print(f"{rd}: " + (f"OOD test avg {100 * t['acc_avg']:.2f}, worst region {100 * t['acc_worst_region']:.2f} "
                           f"({worst_region_name(t)})" if t else json.dumps({s: r["acc_avg"] for s, r in res.items()})))


if __name__ == "__main__":
    main()
