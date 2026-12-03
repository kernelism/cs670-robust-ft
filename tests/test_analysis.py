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


@pytest.fixture()
def fake_outputs(contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    out = tmp_path / "outputs"
    ev = lambda a, b: {"id_val": a, "id_test": a, "val": b, "test": b}
    for bb in ["test_vit"]:
        _fake_run(out, f"lp_{bb}", meta, {**ev(0.7, 0.5), "train": 0.8}, dict(method="lp", backbone=bb, seed=0))
        for lr, a in [(1e-5, 0.6), (3e-5, 0.9)]:
            for s in [0, 1]:
                _fake_run(out, f"ft_{bb}_lr{lr:g}_s{s}", meta, ev(a, 0.4),
                          dict(method="ft", backbone=bb, lr=lr, seed=s, status="done"))
                _fake_run(out, f"lpft_{bb}_lr{lr:g}_s{s}", meta, ev(a, 0.6),
                          dict(method="lpft", backbone=bb, lr=lr, seed=s, status="done"))
        for alpha, (a, b) in zip([0.0, 0.5, 1.0], [(0.7, 0.5), (0.8, 0.75), (0.95, 0.6)]):
            _fake_run(out, f"wise_x/a{alpha:.1f}", meta, ev(a, b),
                      dict(method="wise", backbone=bb, alpha=alpha, lr=3e-5, seed=0, ft_method="lpft",
                           wise_group="wise_x"))
    return out


def test_discover_runs_reads_metadata_and_nested_wise_runs(fake_outputs):
    runs = discover_runs(fake_outputs)
    assert len(runs) == 1 + 4 + 4 + 3
    assert set(runs.method) == {"lp", "ft", "lpft", "wise"}
    assert "wise_x/a0.5" in set(runs.run)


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
    assert len(runs) == 12
    sel = pd.read_csv(out / "selected.csv")
    ft = sel[sel.method == "ft"].iloc[0]
    assert ft.lr == pytest.approx(3e-5) and ft.n_seeds == 2  # best mean id_val
    wise = pd.read_csv(out / "wise.csv")
    assert {"alpha", "id_acc", "ood_acc", "chosen_on_id_val", "chosen_on_val"} <= set(wise.columns)
    assert wise[wise.chosen_on_id_val].alpha.iloc[0] == pytest.approx(1.0)
    assert wise[wise.chosen_on_val].alpha.iloc[0] == pytest.approx(0.5)
    for f in ["per_year.csv", "per_region.csv", "per_class_drop.csv", "class_region.csv", "worst_region_classes.csv",
              "shift_decomposition.csv", "confusion_growth.csv", "coverage_region.csv", "coverage_year.csv",
              "coverage_class.csv", "method_deltas.csv", "method_deltas_summary.csv"]:
        assert (out / f).exists(), f
    pc = pd.read_csv(out / "per_class_drop.csv")
    assert {"backbone", "method", "category", "n_id", "n_ood", "acc_drop", "acc_drop_lo", "n_train"} <= set(pc.columns)
    assert set(pc.method) == {"lp", "ft", "lpft", "wise"}
    wr = pd.read_csv(out / "worst_region_classes.csv")
    assert "Other" not in set(wr.region_name)
    sd = pd.read_csv(out / "shift_decomposition.csv")
    assert {"y", "region_name"} <= set(sd["by"])
    md = pd.read_csv(out / "method_deltas.csv")
    assert {"lpft - ft", "wise - ft"} <= set(md.comparison)
    pr = pd.read_csv(out / "per_region.csv")
    assert {"acc_id", "acc_ood", "n_train"} <= set(pr.columns)
    for f in ["year_curve_test_vit.png", "class_drop_test_vit.png", "region_bars_test_vit.png",
              "wise_curve_wise_x.png"]:
        assert (out / "figures" / f).stat().st_size > 1000, f
