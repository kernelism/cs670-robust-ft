import numpy as np
import pandas as pd
import pytest

from rft.cross_backbone import agg_seeds, align_clip_split, run_summary, select_alpha, split_meta


def _meta():
    # rows deliberately not in idx order; region "Other" is the worst but must be excluded
    rows = [
        # idx, split, y, region_name, year
        (30, "test", 1, "Africa", 2017), (10, "test", 0, "Europe", 2016), (20, "test", 2, "Other", 2016),
        (40, "test", 0, "Europe", 2017),
        (5, "id_test", 1, "Asia", 2010), (3, "id_test", 0, "Asia", 2011),
        (7, "id_val", 0, "Asia", 2010), (8, "val", 2, "Asia", 2014),
    ]
    m = pd.DataFrame(rows, columns=["idx", "split", "y", "region_name", "year"])
    m["category"] = "c" + m.y.astype(str)
    m["region"] = 0
    return m


def test_align_uses_idx_order_within_split():
    s = split_meta(_meta())
    assert list(s["test"].idx) == [10, 20, 30, 40]
    d = align_clip_split(np.array([0, 2, 0, 0]), s["test"])  # idx 10 ok, 20 ok, 30 wrong, 40 ok
    assert d.correct.tolist() == [True, True, False, True]
    assert d.y.tolist() == [0, 2, 1, 0]


def test_align_rejects_length_mismatch():
    s = split_meta(_meta())
    with pytest.raises(ValueError):
        align_clip_split(np.array([0, 1, 2]), s["test"])


def test_run_summary_excludes_other_and_uses_percent():
    s = split_meta(_meta())
    preds = {"test": [0, 0, 1, 1], "id_test": [0, 1], "id_val": [0], "val": [2]}  # by idx order
    run = {k: align_clip_split(np.array(v), s[k]) for k, v in preds.items()}
    r = run_summary(run)
    assert r["ood_test"] == pytest.approx(50.0)  # idx10 ok, 20 wrong (Other), 30 ok, 40 wrong
    assert r["id_test"] == pytest.approx(100.0)  # sorted idx 3 (y=0), 5 (y=1) vs preds 0, 1
    assert r["worst_region_name"] != "Other"
    assert r["worst_region_name"] == "Europe" and r["worst_region"] == pytest.approx(50.0)
    assert r["worst_year_which"] == 2016 and r["worst_year"] == pytest.approx(50.0)
    assert r["gap"] == pytest.approx(r["id_test"] - r["ood_test"])


def test_select_alpha_restricted_to_grid():
    pa = {a: {"id_val": v} for a, v in [(0.0, 1), (0.3, 99), (0.8, 5), (0.9, 50), (1.0, 4)]}
    assert select_alpha(pa) == 0.8  # 0.3 and 0.9 are off the CLIP grid
    assert select_alpha(pa, grid=tuple(pa)) == 0.3


def test_agg_seeds_sample_std():
    rows = [dict(id_test=1.0, ood_test=2.0, worst_region=0, worst_year=0, gap=0, id_val=0, ood_val=0,
                 worst_region_name="Africa", worst_year_which=2017) for _ in range(3)]
    rows[1]["ood_test"], rows[2]["ood_test"] = 4.0, 6.0
    a = agg_seeds(rows)
    assert a["n_seeds"] == 3 and a["ood_test"] == pytest.approx(4.0)
    assert a["ood_test_std"] == pytest.approx(2.0)  # ddof=1
    assert np.isnan(agg_seeds(rows[:1])["ood_test_std"])
