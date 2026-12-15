import pandas as pd
import pytest

from rft import leaderboard as LB


def test_wilds_rows_are_the_published_numbers():
    t = LB.wilds_table()
    assert LB.SOURCE_URL == "https://wilds.stanford.edu/leaderboard/" and LB.ACCESSED == "2026-12-15"
    assert len(t) == 6 and (t.n_seeds == 3).all() and (t.source == "WILDS leaderboard").all()
    got = {r.entry: (r.worst_region, r.worst_region_std, r.ood_avg, r.ood_avg_std) for r in t.itertuples()}
    assert got["Latent Domain Modeling (w/ GeoCLIP)"] == (55.7, 1.15, 66.6, 0.71)
    assert got["AutoFT"] == (51.8, 0.41, 68.2, 0.05)
    assert got["SGD (Freeze-Embed)"] == (50.3, 1.1, 68.3, 0.42)
    assert got["Model Soups"] == (47.6, 0.33, 69.5, 0.08)
    assert got["ERM"] == (46.1, 0.59, 66.9, 0.17)
    assert got["ERM (grid search)"] == (31.3, 0.17, 52.7, 0.23)
    # foundation-model entries carry the extra-pretraining-data asterisk; the DenseNet121 baseline does not
    assert t.set_index("entry").extra_data.to_dict() == {
        "Latent Domain Modeling (w/ GeoCLIP)": True, "AutoFT": True, "SGD (Freeze-Embed)": True,
        "Model Soups": True, "ERM": True, "ERM (grid search)": False}


def _ours():
    return pd.DataFrame([
        dict(backbone="dinov2_vitb14", method="ft", n_seeds=3, worst_region=44.5, worst_region_std=0.8,
             ood_avg=64.4, ood_avg_std=0.3, alpha=None),
        dict(backbone="dinov3_vitl16_sat", method="wise", n_seeds=1, worst_region=58.0, worst_region_std=float("nan"),
             ood_avg=70.0, ood_avg_std=float("nan"), alpha="0.8"),
    ])


def test_build_merges_sorts_by_worst_region_and_marks_old_recipe():
    b = LB.build(_ours())
    assert len(b) == 8
    assert b.worst_region.tolist() == sorted(b.worst_region, reverse=True)
    assert b["rank"].tolist() == list(range(1, 9))
    ours = b[b.source == "ours"].set_index("backbone")
    assert ours.loc["dinov2_vitb14", "recipe"] == "old recipe"
    assert ours.loc["dinov3_vitl16_sat", "recipe"] == "matched recipe"
    assert ours.extra_data.all()
    assert b.iloc[0].backbone == "dinov3_vitl16_sat"


def test_markdown_has_mean_std_asterisks_and_source():
    md = LB.to_markdown(LB.build(_ours()))
    assert LB.SOURCE_URL in md and LB.ACCESSED in md
    assert "55.7 (1.15)" in md and "44.5 (0.8)" in md
    assert "AutoFT*" in md and "ERM (grid search) |" in md
    assert "old recipe" in md
    assert "58.0 |" in md  # one seed: no std
