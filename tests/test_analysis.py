import json
import zlib

import numpy as np
import pandas as pd
import pytest

from rft.analysis import discover_runs, run_metrics
from rft.analysis import main as analysis_main
from rft.evaluate import write_preds

SPLITS = ["train", "id_val", "id_test", "val", "test"]


def _fake_run(out, run, meta, acc_by_split, info, seed=0):
    rng = np.random.default_rng(zlib.crc32(run.encode()))
    for split in SPLITS:
        if split not in acc_by_split:
            continue
        m = meta[meta.split == split]
        y = m.y.to_numpy()
        hit = np.zeros(len(y), dtype=bool)  # exactly round(acc * n) correct, at random positions
        hit[rng.permutation(len(y))[: int(round(acc_by_split[split] * len(y)))]] = True
        pred = np.where(hit, y, (y + 1) % 4)
        logits = np.eye(4, dtype=np.float32)[pred] * 5
        write_preds(out / run, split, m.idx.to_numpy(), y, logits)
    (out / run / "run.json").write_text(json.dumps(info))


WISE_ALPHAS = [0.0, 0.5, 1.0]


@pytest.fixture()
def fake_outputs(contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    out = tmp_path / "outputs"
    ev = lambda a, b: {"id_val": a, "id_test": a, "val": b, "test": b}
    bb = "test_vit"
    _fake_run(out, f"lp_{bb}", meta, {**ev(0.7, 0.5), "train": 0.8}, dict(method="lp", backbone=bb, seed=0))
    _fake_run(out, f"zs_{bb}", meta, ev(0.3, 0.3), dict(method="zeroshot", backbone=bb, head_hash="hzs"))
    # seed 0 prefers lr 3e-5; the mean over seeds would prefer 1e-5 (0.775 vs 0.7)
    for lr, accs in [(1e-5, (0.6, 0.95)), (3e-5, (0.9, 0.5))]:
        for s, a in zip([0, 1], accs):
            _fake_run(out, f"ft_{bb}_lr{lr:g}_s{s}", meta, ev(a, 0.4),
                      dict(method="ft", backbone=bb, lr=lr, seed=s, status="done"))
            _fake_run(out, f"lpft_{bb}_lr{lr:g}_s{s}", meta, ev(a, 0.6),
                      dict(method="lpft", backbone=bb, lr=lr, seed=s, status="done", init_head_hash="hlp"))
    _fake_run(out, f"ft_zs_{bb}_lr1e-05_s0", meta, ev(0.8, 0.5),
              dict(method="ft_zs", backbone=bb, lr=1e-5, seed=0, status="done", init_head_hash="hzs"))

    def wise(group, method, ft_method, lr, seed, h0, accs):
        for alpha, (a, b) in zip(WISE_ALPHAS, accs):
            _fake_run(out, f"{group}/a{alpha:.1f}", meta, ev(a, b),
                      dict(method=method, backbone=bb, alpha=alpha, lr=lr, seed=seed, ft_method=ft_method,
                           wise_group=group, theta0_head_hash=h0, theta1_init_head_hash=h0))

    good = [(0.7, 0.5), (0.8, 0.75), (0.95, 0.6)]
    wise("wise_s0", "wise", "lpft", 3e-5, 0, "hlp", good)
    wise("wise_s1", "wise", "lpft", 3e-5, 1, "hlp", good)
    wise("wise_lr1e-5", "wise", "lpft", 1e-5, 0, "hlp", [(0.7, 0.125), (0.75, 0.125), (0.95, 0.125)])
    wise("wise_zs", "wise_zs", "ft_zs", 1e-5, 0, "hzs", [(0.3, 0.3), (0.85, 0.6), (0.8, 0.5)])
    return out


def test_discover_runs_reads_metadata_and_nested_wise_runs(fake_outputs):
    runs = discover_runs(fake_outputs)
    assert len(runs) == 1 + 1 + 4 + 4 + 1 + 4 * 3
    assert set(runs.method) == {"lp", "zeroshot", "ft", "lpft", "ft_zs", "wise", "wise_zs"}
    assert "wise_s0/a0.5" in set(runs.run)
    assert set(runs[runs.method == "lpft"].init_head_hash) == {"hlp"}


def test_run_metrics_exclude_other_from_worst_region(fake_outputs, contract):
    meta = pd.read_parquet(contract / "metadata.parquet")
    r = run_metrics(fake_outputs / "lp_test_vit", meta, n_boot=100)
    for k in ["id_acc", "ood_acc", "worst_region_ood", "worst_year_ood", "id_ood_gap", "ood_acc_lo", "ood_acc_hi",
              "worst_region_ood_lo", "id_val_acc", "val_acc"]:
        assert k in r
    assert r["worst_region_ood_name"] != "Other"
    assert r["id_ood_gap"] == pytest.approx(r["id_acc"] - r["ood_acc"])


def test_analysis_cli_writes_tables_and_figures(fake_outputs, contract, tmp_path):
    out = tmp_path / "analysis"
    analysis_main(["--outputs", str(fake_outputs), "--data_dir", str(contract), "--out", str(out), "--n_boot", "50"])
    runs = pd.read_csv(out / "runs.csv")
    assert len(runs) == 23
    wise = pd.read_csv(out / "wise.csv")
    assert {"alpha", "id_acc", "ood_acc", "chosen_on_id_val", "chosen_on_val"} <= set(wise.columns)
    w0 = wise[wise.wise_group == "wise_s0"]
    assert w0[w0.chosen_on_id_val].alpha.iloc[0] == pytest.approx(1.0)
    assert w0[w0.chosen_on_val].alpha.iloc[0] == pytest.approx(0.5)
    for f in ["per_year.csv", "per_region.csv", "per_class_drop.csv", "class_region.csv", "worst_region_classes.csv",
              "shift_decomposition.csv", "confusion_growth.csv", "coverage_region.csv", "coverage_year.csv",
              "coverage_class.csv", "method_deltas.csv", "method_deltas_summary.csv"]:
        assert (out / f).exists(), f
    pc = pd.read_csv(out / "per_class_drop.csv")
    assert {"backbone", "method", "category", "n_id", "n_ood", "acc_drop", "acc_drop_lo", "n_train"} <= set(pc.columns)
    assert set(pc.method) == {"zeroshot", "lp", "ft", "ft_zs", "lpft", "wise", "wise_zs"}
    wr = pd.read_csv(out / "worst_region_classes.csv")
    assert "Other" not in set(wr.region_name)
    sd = pd.read_csv(out / "shift_decomposition.csv")
    assert {"y", "region_name"} <= set(sd["by"])
    md = pd.read_csv(out / "method_deltas.csv")
    assert {"lpft - ft", "wise - ft"} <= set(md.comparison)
    pr = pd.read_csv(out / "per_region.csv")
    assert {"acc_id", "acc_ood", "n_train"} <= set(pr.columns)
    for f in ["year_curve_test_vit.png", "class_drop_test_vit.png", "region_bars_test_vit.png",
              "wise_curve_wise_s0.png"]:
        assert (out / "figures" / f).stat().st_size > 1000, f


def _cli(fake_outputs, contract, tmp_path):
    out = tmp_path / "analysis"
    analysis_main(["--outputs", str(fake_outputs), "--data_dir", str(contract), "--out", str(out), "--n_boot", "50"])
    return out


def test_lr_is_selected_on_seed0_then_all_seeds_at_that_lr_are_aggregated(fake_outputs, contract, tmp_path):
    sel = pd.read_csv(_cli(fake_outputs, contract, tmp_path) / "selected.csv").set_index("method")
    for m in ("ft", "lpft"):
        assert sel.loc[m, "lr"] == pytest.approx(3e-5)  # seed 0 winner, not the 2-seed mean winner (1e-5)
        assert sel.loc[m, "n_seeds"] == 2 and sel.loc[m, "selected_on_seed"] == 0
        assert sel.loc[m, "id_val_acc"] == pytest.approx((0.875 + 0.5) / 2, abs=0.04)


def test_wise_groups_are_never_averaged_together(fake_outputs, contract, tmp_path):
    sel = pd.read_csv(_cli(fake_outputs, contract, tmp_path) / "selected.csv").set_index("method")
    assert {"wise", "wise[lpft lr=1e-05]", "wise_zs"} <= set(sel.index)
    w = sel.loc["wise"]
    assert w.lr == pytest.approx(3e-5) and w.n_seeds == 2
    assert w.ood_acc == pytest.approx(14 / 24)  # alpha=1 for both seeds; the 0.125 group is not mixed in
    assert sel.loc["wise[lpft lr=1e-05]", "ood_acc"] == pytest.approx(0.125, abs=0.01)
    assert sel.loc["wise_zs", "theta0_head_hash"] == "hzs"


def test_method_deltas_have_paired_cis_overall_and_per_region(fake_outputs, contract, tmp_path):
    out = _cli(fake_outputs, contract, tmp_path)
    md = pd.read_csv(out / "method_deltas.csv")
    assert {"delta_lo", "delta_hi"} <= set(md.columns)
    ov = md[(md.dimension == "overall") & (md.comparison == "lpft - ft") & (md.metric == "acc_ood")].iloc[0]
    assert ov.delta_lo <= ov.delta <= ov.delta_hi
    reg = md[(md.dimension == "region") & (md.comparison == "lpft - ft")]
    assert len(reg) >= 5 and reg.delta_lo.notna().all()
    seeds = pd.read_csv(out / "method_deltas_seeds.csv")
    lf = seeds[(seeds.comparison == "lpft - ft") & (seeds.metric == "acc_ood")]
    assert sorted(lf.seed) == [0, 1]
    summ = pd.read_csv(out / "method_deltas_summary.csv")
    o = summ[(summ.dimension == "overall") & (summ.comparison == "lpft - ft") & (summ.metric == "acc_ood")].iloc[0]
    assert o.n_seed_pairs == 2 and "seed_delta_std" in summ.columns
