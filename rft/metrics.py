"""Metrics computed from per-example predictions joined with metadata (never from model state).

Conventions: `df` has a boolean `correct` column plus metadata columns (y, category, region,
region_name, year, split). ID = id_test, OOD = test unless stated otherwise.

Bootstrap: resampling n rows with replacement is the same in distribution as drawing group
counts from a multinomial and then per-group correct counts from a binomial, so the CIs below
use that exact shortcut (fast, no n_boot x n index matrices).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OTHER_REGION = "Other"  # WILDS excludes it from worst-region accuracy (fmow_dataset.py eval())


def attach_meta(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["idx", "category", "region", "region_name", "year"] if c in meta.columns]
    d = preds.merge(meta[cols], on="idx", how="left", validate="one_to_one")
    d["correct"] = d["y"].to_numpy() == d["pred"].to_numpy()
    return d


def accuracy(df: pd.DataFrame) -> float:
    return float(np.mean(df["correct"])) if len(df) else float("nan")


def group_accuracy(df: pd.DataFrame, by) -> pd.DataFrame:
    g = df.groupby(by, observed=True)["correct"].agg(["size", "sum"]).reset_index()
    g = g.rename(columns={"size": "n", "sum": "correct"})
    g["correct"] = g["correct"].astype(int)
    g["acc"] = g["correct"] / g["n"]
    return g


def worst_group(df: pd.DataFrame, by: str = "region_name", exclude=(OTHER_REGION,)):
    g = group_accuracy(df, by)
    g = g[(g.n > 0) & ~g[by].isin(exclude)]
    if g.empty:
        return float("nan"), None
    row = g.loc[g.acc.idxmin()]
    return float(row.acc), row[by]


def _binom_acc(rng, n, p, n_boot):
    n = np.asarray(n)
    p = np.asarray(p)
    return rng.binomial(n, p, size=(n_boot,) + n.shape) / np.maximum(n, 1)


def bootstrap_samples(df: pd.DataFrame, stat: str, n_boot: int = 1000, seed: int = 0, by: str = "region_name",
                      exclude=(OTHER_REGION,)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if stat == "acc":
        return _binom_acc(rng, len(df), accuracy(df), n_boot)
    if stat in ("worst_region", "worst_group"):
        g = group_accuracy(df, by)
        keep = ~g[by].isin(exclude).to_numpy()
        counts = rng.multinomial(len(df), g.n.to_numpy() / len(df), size=n_boot)  # (B, G)
        correct = rng.binomial(counts, g.acc.to_numpy()[None, :])
        acc = np.where(counts > 0, correct / np.maximum(counts, 1), np.inf)
        acc[:, ~keep] = np.inf
        return acc.min(axis=1)
    raise ValueError(stat)


def bootstrap_ci(df, stat="acc", n_boot=1000, seed=0, level=0.95, **kw):
    s = bootstrap_samples(df, stat, n_boot, seed, **kw)
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def gap_ci(id_df, ood_df, n_boot=1000, seed=0, level=0.95):
    d = bootstrap_samples(id_df, "acc", n_boot, seed) - bootstrap_samples(ood_df, "acc", n_boot, seed + 1)
    a = (1 - level) / 2
    return float(np.quantile(d, a)), float(np.quantile(d, 1 - a))


def reweighted_accuracy(df: pd.DataFrame, by, weights: pd.Series) -> float:
    """sum_g w_g * acc(g), with w renormalised over the groups present in `df`."""
    g = group_accuracy(df, by).set_index(by)
    w = weights.reindex(g.index).fillna(0.0).astype(float)
    if w.sum() <= 0:
        return float("nan")
    return float((w / w.sum() * g.acc).sum())


def shift_decomposition(id_df, ood_df, train_counts: pd.Series, by, n_boot: int = 0, seed: int = 0) -> dict:
    """Split the ID->OOD drop into a mix part and an appearance part, at the train mix of `by`.

    total_drop       = id_acc - ood_acc
    mix_shift        = ood_acc_train_mix - ood_acc     (drop explained by `by`'s frequencies changing)
    appearance_shift = id_acc_train_mix - ood_acc_train_mix (drop at a fixed train mix: p(x|group) changed)
    id_mix_residual  = id_acc - id_acc_train_mix       (~0: id_test already follows the train mix)
    Weights are restricted to groups present in both eval sets (train_mass_covered reports how
    much of the train distribution that keeps)."""
    gi = group_accuracy(id_df, by).set_index(by)
    go = group_accuracy(ood_df, by).set_index(by)
    common = gi.index.intersection(go.index)
    w = train_counts.reindex(common).fillna(0.0).astype(float)
    covered = float(w.sum() / train_counts.sum()) if train_counts.sum() else float("nan")
    w = w / w.sum()
    id_acc, ood_acc = accuracy(id_df), accuracy(ood_df)
    id_rw = float((w * gi.acc.reindex(common)).sum())
    ood_rw = float((w * go.acc.reindex(common)).sum())
    out = dict(by=by if isinstance(by, str) else "+".join(by), id_acc=id_acc, ood_acc=ood_acc,
               id_acc_train_mix=id_rw, ood_acc_train_mix=ood_rw, total_drop=id_acc - ood_acc,
               mix_shift=ood_rw - ood_acc, appearance_shift=id_rw - ood_rw, id_mix_residual=id_acc - id_rw,
               train_mass_covered=covered, n_groups=len(common))
    if n_boot:
        rng = np.random.default_rng(seed)
        ai = _binom_acc(rng, gi.n.to_numpy(), gi.acc.to_numpy(), n_boot)
        ao = _binom_acc(rng, go.n.to_numpy(), go.acc.to_numpy(), n_boot)
        ai_c = pd.DataFrame(ai, columns=gi.index)[common].to_numpy()
        ao_c = pd.DataFrame(ao, columns=go.index)[common].to_numpy()
        ood_raw = ao @ (go.n.to_numpy() / go.n.sum())
        mix = ao_c @ w.to_numpy() - ood_raw
        app = ai_c @ w.to_numpy() - ao_c @ w.to_numpy()
        for name, s in (("mix_shift", mix), ("appearance_shift", app)):
            out[f"{name}_lo"], out[f"{name}_hi"] = float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))
    return out


def per_class_drop(id_df, ood_df, n_boot=1000, seed=0, by="y") -> pd.DataFrame:
    gi = group_accuracy(id_df, by).set_index(by)
    go = group_accuracy(ood_df, by).set_index(by)
    t = pd.DataFrame({"n_id": gi.n, "acc_id": gi.acc}).join(pd.DataFrame({"n_ood": go.n, "acc_ood": go.acc}),
                                                          how="outer")
    t[["n_id", "n_ood"]] = t[["n_id", "n_ood"]].fillna(0).astype(int)
    t["acc_drop"] = t.acc_id - t.acc_ood
    both = t.n_id.gt(0) & t.n_ood.gt(0)
    rng = np.random.default_rng(seed)
    lo = np.full(len(t), np.nan)
    hi = np.full(len(t), np.nan)
    if both.any():
        s = (_binom_acc(rng, t.n_id[both].to_numpy(), t.acc_id[both].to_numpy(), n_boot)
             - _binom_acc(rng, t.n_ood[both].to_numpy(), t.acc_ood[both].to_numpy(), n_boot))
        lo[both.to_numpy()] = np.quantile(s, 0.025, axis=0)
        hi[both.to_numpy()] = np.quantile(s, 0.975, axis=0)
    t["acc_drop_lo"], t["acc_drop_hi"] = lo, hi
    t = t.reset_index().rename(columns={"index": by})
    return t.sort_values(["acc_drop", by], ascending=[False, True], na_position="last").reset_index(drop=True)


def confusion_growth(id_df, ood_df) -> pd.DataFrame:
    """Off-diagonal confusion rates P(pred=j | y=i), ID vs OOD, ranked by growth."""
    def rates(d):
        c = d.groupby(["y", "pred"]).size().rename("count").reset_index()
        n = d.groupby("y").size().rename("n_true")
        c = c.join(n, on="y")
        c["rate"] = c["count"] / c["n_true"]
        return c.set_index(["y", "pred"])

    ri, ro = rates(id_df), rates(ood_df)
    t = ri.add_suffix("_id").join(ro.add_suffix("_ood"), how="outer").reset_index()
    t = t[t.y != t.pred]
    n_id = id_df.groupby("y").size()
    n_ood = ood_df.groupby("y").size()
    t["n_true_id"] = t.y.map(n_id).fillna(0).astype(int)
    t["n_true_ood"] = t.y.map(n_ood).fillna(0).astype(int)
    for s in ("id", "ood"):
        t[f"count_{s}"] = t[f"count_{s}"].fillna(0).astype(int)
        t[f"rate_{s}"] = t[f"rate_{s}"].fillna(0.0)
    t["growth"] = t.rate_ood - t.rate_id
    cols = ["y", "pred", "n_true_id", "count_id", "rate_id", "n_true_ood", "count_ood", "rate_ood", "growth"]
    return t[cols].sort_values(["growth", "count_ood"], ascending=False).reset_index(drop=True)


def coverage(meta: pd.DataFrame, by, splits=("train", "id_val", "id_test", "val", "test")) -> pd.DataFrame:
    """Images per group in each split (train first), plus the train share."""
    t = meta.groupby([by, "split"], observed=True).size().unstack("split", fill_value=0)
    t = t.reindex(columns=[s for s in splits], fill_value=0)
    t.columns = [f"n_{s}" for s in t.columns]
    t["share_train"] = t["n_train"] / max(1, t["n_train"].sum())
    return t.reset_index()


def paired_delta_samples(ca, cb, n_boot=1000, rng=None) -> np.ndarray:
    """Paired bootstrap of acc(a) - acc(b) on the same examples. Resampling example indices jointly
    equals a multinomial over the four (correct_a, correct_b) cells; only the discordant cells move."""
    rng = rng if rng is not None else np.random.default_rng(0)
    ca, cb = np.asarray(ca, bool), np.asarray(cb, bool)
    n = len(ca)
    if n == 0:
        return np.full(n_boot, np.nan)
    cells = np.array([(ca & ~cb).sum(), (~ca & cb).sum(), (ca & cb).sum() + (~ca & ~cb).sum()])
    draws = rng.multinomial(n, cells / n, size=n_boot)
    return (draws[:, 0] - draws[:, 1]) / n


def paired_delta_ci(ca, cb, n_boot=1000, seed=0, level=0.95):
    s = paired_delta_samples(ca, cb, n_boot, np.random.default_rng(seed))
    a = (1 - level) / 2
    d = float(np.mean(np.asarray(ca, bool)) - np.mean(np.asarray(cb, bool)))
    return d, float(np.quantile(s, a)), float(np.quantile(s, 1 - a))
