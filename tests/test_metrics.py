import numpy as np
import pandas as pd
import pytest

from rft import metrics as M


def _df(groups, correct, by="region_name", y=None, pred=None):
    d = pd.DataFrame({by: groups, "correct": np.asarray(correct, dtype=bool)})
    if y is not None:
        d["y"] = y
        d["pred"] = pred
    return d


def test_accuracy_and_group_accuracy():
    d = _df(["A", "A", "B", "B", "B"], [1, 0, 1, 1, 0])
    assert M.accuracy(d) == pytest.approx(0.6)
    g = M.group_accuracy(d, "region_name").set_index("region_name")
    assert g.loc["A", "n"] == 2 and g.loc["A", "acc"] == pytest.approx(0.5)
    assert g.loc["B", "acc"] == pytest.approx(2 / 3)


def test_worst_region_excludes_other():
    d = _df(["Asia"] * 10 + ["Africa"] * 10 + ["Other"] * 10, [1] * 8 + [0] * 2 + [1] * 5 + [0] * 5 + [1] * 1 + [0] * 9)
    acc, name = M.worst_group(d, "region_name")
    assert name == "Africa" and acc == pytest.approx(0.5)


def test_bootstrap_ci_brackets_estimate_and_is_deterministic():
    rng = np.random.default_rng(0)
    d = _df(rng.choice(["Asia", "Africa", "Europe"], 2000), rng.random(2000) < 0.7)
    lo, hi = M.bootstrap_ci(d, "acc", n_boot=500, seed=0)
    assert lo < M.accuracy(d) < hi and hi - lo < 0.06
    assert (lo, hi) == M.bootstrap_ci(d, "acc", n_boot=500, seed=0)
    wlo, whi = M.bootstrap_ci(d, "worst_region", n_boot=500, seed=0)
    assert wlo <= M.worst_group(d, "region_name")[0] <= whi


def test_reweighting_to_train_class_prior_hand_computed():
    # OOD: class 0 has n=80 at 50% acc, class 1 has n=20 at 100% -> raw OOD acc 0.6.
    ood = _df([0] * 80 + [1] * 20, [1] * 40 + [0] * 40 + [1] * 20, by="y")
    train_prior = pd.Series({0: 0.2, 1: 0.8})
    # re-weighted: 0.2 * 0.5 + 0.8 * 1.0 = 0.9
    assert M.reweighted_accuracy(ood, "y", train_prior) == pytest.approx(0.9)


def test_reweighting_ignores_groups_missing_from_eval_and_renormalises():
    ood = _df(["A"] * 4 + ["B"] * 4, [1, 1, 1, 1, 0, 0, 1, 1])  # A 1.0, B 0.5
    w = pd.Series({"A": 0.25, "B": 0.25, "C": 0.5})  # C absent -> weights renormalise to 0.5/0.5
    assert M.reweighted_accuracy(ood, "region_name", w) == pytest.approx(0.75)


def test_shift_decomposition_splits_drop_into_mix_and_appearance():
    # ID (train prior 0.2/0.8): class 0 at 75%, class 1 at 100% -> ID acc 0.95.
    idd = _df([0] * 20 + [1] * 80, [1] * 15 + [0] * 5 + [1] * 80, by="y")
    ood = _df([0] * 80 + [1] * 20, [1] * 40 + [0] * 40 + [1] * 20, by="y")
    train_counts = pd.Series({0: 200, 1: 800})
    r = M.shift_decomposition(idd, ood, train_counts, "y")
    assert r["id_acc"] == pytest.approx(0.95) and r["ood_acc"] == pytest.approx(0.6)
    assert r["ood_acc_train_mix"] == pytest.approx(0.9)
    assert r["id_acc_train_mix"] == pytest.approx(0.95)
    assert r["mix_shift"] == pytest.approx(0.30)  # 0.9 - 0.6: drop explained by class mix alone
    assert r["appearance_shift"] == pytest.approx(0.05)  # 0.95 - 0.9 at a fixed class mix
    assert r["total_drop"] == pytest.approx(r["mix_shift"] + r["appearance_shift"] + r["id_mix_residual"])


def test_per_class_drop_is_ranked_with_counts_and_ci():
    idd = _df([0] * 50 + [1] * 50, [1] * 50 + [1] * 40 + [0] * 10, by="y")  # c0 1.0, c1 0.8
    ood = _df([0] * 40 + [1] * 40, [1] * 20 + [0] * 20 + [1] * 32 + [0] * 8, by="y")  # c0 0.5, c1 0.8
    t = M.per_class_drop(idd, ood, n_boot=300, seed=0)
    assert list(t.y) == [0, 1]
    assert t.iloc[0].acc_drop == pytest.approx(0.5) and t.iloc[1].acc_drop == pytest.approx(0.0)
    assert t.iloc[0].n_id == 50 and t.iloc[0].n_ood == 40
    assert t.iloc[0].acc_drop_lo < 0.5 < t.iloc[0].acc_drop_hi


def test_confusion_growth_finds_the_pair_that_grows():
    y_id = np.array([0] * 10 + [1] * 10)
    p_id = y_id.copy()
    y_ood = np.array([0] * 10 + [1] * 10)
    p_ood = y_ood.copy()
    p_ood[:3] = 1  # 30% of class 0 now called 1
    idd = pd.DataFrame({"y": y_id, "pred": p_id})
    ood = pd.DataFrame({"y": y_ood, "pred": p_ood})
    t = M.confusion_growth(idd, ood)
    top = t.iloc[0]
    assert (top.y, top.pred) == (0, 1)
    assert top.rate_id == 0 and top.rate_ood == pytest.approx(0.3) and top.growth == pytest.approx(0.3)
    assert top.count_ood == 3


def test_coverage_counts_and_shares():
    meta = pd.DataFrame({"split": ["train"] * 4 + ["test"] * 2, "region_name": ["A", "A", "A", "B", "B", "C"]})
    c = M.coverage(meta, "region_name").set_index("region_name")
    assert c.loc["A", "n_train"] == 3 and c.loc["B", "share_train"] == pytest.approx(0.25)
    assert c.loc["C", "n_train"] == 0 and c.loc["C", "n_test"] == 1


def test_paired_bootstrap_of_identical_predictions_has_zero_width():
    c = np.random.default_rng(0).random(500) < 0.6
    d, lo, hi = M.paired_delta_ci(c, c, n_boot=200, seed=0)
    assert d == 0 and lo == 0 and hi == 0  # an unpaired bootstrap would give a wide interval here


def test_paired_bootstrap_hand_example():
    a = np.array([1, 1, 0, 0] * 100, dtype=bool)
    b = np.array([1, 0, 0, 0] * 100, dtype=bool)
    d, lo, hi = M.paired_delta_ci(a, b, n_boot=500, seed=0)
    assert d == pytest.approx(0.25) and lo < 0.25 < hi and lo > 0.15
