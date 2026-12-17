import json
import zlib

import numpy as np
import pandas as pd
import pytest

from rft import satellite_report as SR
from rft import wilds_eval as W
from rft.evaluate import read_preds, write_preds

SPLITS = ["id_val", "id_test", "val", "test"]


def _fake_run(out, run, meta, acc_by_split, info):
    rng = np.random.default_rng(zlib.crc32(run.encode()))
    for split, acc in acc_by_split.items():
        m = meta[meta.split == split]
        y = m.y.to_numpy()
        hit = np.zeros(len(y), dtype=bool)
        hit[rng.permutation(len(y))[: int(round(acc * len(y)))]] = True
        pred = np.where(hit, y, (y + 1) % 4)
        write_preds(out / run, split, m.idx.to_numpy(), y, np.eye(4, dtype=np.float32)[pred] * 5)
    (out / run / "run.json").write_text(json.dumps(info))


def _ev(idv, ood):
    return {"id_val": idv, "id_test": idv, "val": ood, "test": ood}


def _backbone(out, meta, bb, lp, ft, lpft, wise):
    """lp/ft/lpft = (id_val, ood) accuracies; wise = {alpha: (id_val, ood)}. id_val has 16 rows, test 24."""
    _fake_run(out, f"lp_{bb}", meta, _ev(*lp), dict(method="lp", backbone=bb, seed=0))
    for s in (0, 1):
        _fake_run(out, f"ft_{bb}_lr3e-05_s{s}", meta, _ev(*ft), dict(method="ft", backbone=bb, lr=3e-5, seed=s))
    _fake_run(out, f"lpft_{bb}_lr3e-05_s0", meta, _ev(*lpft),
              dict(method="lpft", backbone=bb, lr=3e-5, seed=0, init_head_hash="h"))
    g = f"wise_lpft_{bb}_lr3e-05_s0"
    for a, accs in wise.items():
        _fake_run(out, f"{g}/a{a:.1f}", meta, _ev(*accs),
                  dict(method="wise", backbone=bb, alpha=a, lr=3e-5, seed=0, ft_method="lpft", wise_group=g,
                       theta0_head_hash="h", theta1_init_head_hash="h"))


@pytest.fixture()
def outputs(contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    out = tmp_path / "outputs"
    # new backbone: WiSE wins on id_val (15/16 vs 14/16) -> robust choice = WiSE, OOD gain = 0.75 - 0.5
    _backbone(out, meta, "dinov3_vitl16_sat", lp=(0.5, 0.5), ft=(0.75, 0.5), lpft=(0.875, 0.625),
              wise={0.0: (0.5, 0.5), 0.5: (0.75, 0.625), 1.0: (0.9375, 0.75)})
    # old backbone: LP-FT wins on id_val -> robust choice = LP-FT, OOD gain = 0.5 - 0.75
    _backbone(out, meta, "dinov2_vitb14", lp=(0.25, 0.25), ft=(0.75, 0.75), lpft=(0.875, 0.5),
              wise={0.0: (0.25, 0.25), 1.0: (0.5, 0.875)})
    return out


def _cli(outputs, contract, tmp_path):
    out = tmp_path / "report"
    SR.main(["--outputs", str(outputs), "--data_dir", str(contract), "--out", str(out), "--n_boot", "20"])
    return out


def _wilds(outputs, contract, run, split="test"):
    meta = pd.read_parquet(contract / "metadata.parquet")
    return W.evaluate(read_preds(outputs / run / f"preds_{split}.parquet"), meta)


def test_main_scatter_x_is_lp_ood_and_y_is_id_val_chosen_robust_minus_ft(outputs, contract, tmp_path):
    out = _cli(outputs, contract, tmp_path)
    sc = pd.read_csv(out / "main_scatter.csv").set_index("backbone")
    new, old = sc.loc["dinov3_vitl16_sat"], sc.loc["dinov2_vitb14"]
    assert new.lp_ood_avg == pytest.approx(50.0) and old.lp_ood_avg == pytest.approx(25.0)
    assert new.robust_method == "wise" and new.robust_alpha == pytest.approx(1.0)
    assert new.gain_ood_avg == pytest.approx(25.0)
    assert old.robust_method == "lpft" and old.gain_ood_avg == pytest.approx(-25.0)
    # the OOD-test oracle (max over LP-FT / WiSE on test) is reported, not plotted: old WiSE a=1.0 has 87.5 OOD
    # but loses on id_val
    assert old.gain_ood_avg_max_on_test == pytest.approx(12.5)
    assert bool(old.old_recipe) and not bool(new.old_recipe)
    # worst-region panel: official-evaluator worst region, robust (chosen) minus FT seed mean
    wr = lambda run: 100 * _wilds(outputs, contract, run)["acc_worst_region"]
    ft_wr = np.mean([wr(f"ft_dinov3_vitl16_sat_lr3e-05_s{s}") for s in (0, 1)])
    assert new.lp_worst_region == pytest.approx(wr("lp_dinov3_vitl16_sat"))
    assert new.gain_worst_region == pytest.approx(wr("wise_lpft_dinov3_vitl16_sat_lr3e-05_s0/a1.0") - ft_wr)
    for f in ("fig_pretrain_vs_gain.png", "fig_pretrain_vs_gain.pdf"):
        assert (out / f).stat().st_size > 1000


def test_leaderboard_written_with_our_selected_runs(outputs, contract, tmp_path):
    out = _cli(outputs, contract, tmp_path)
    lb = pd.read_csv(out / "leaderboard.csv")
    ours = lb[lb.source == "ours"]
    assert set(zip(ours.backbone, ours.method)) == {(b, m) for b in ("dinov3_vitl16_sat", "dinov2_vitb14")
                                                     for m in ("lp", "ft", "lpft", "wise")}
    ft = ours[(ours.backbone == "dinov3_vitl16_sat") & (ours.method == "ft")].iloc[0]
    assert ft.n_seeds == 2 and ft.ood_avg == pytest.approx(50.0)
    assert (ours[ours.backbone == "dinov2_vitb14"].recipe == "old recipe").all()
    assert lb.worst_region.tolist() == sorted(lb.worst_region, reverse=True)
    assert "WILDS" in (out / "leaderboard.md").read_text()


def test_per_run_wilds_numbers_and_per_backbone_tables(outputs, contract, tmp_path):
    out = _cli(outputs, contract, tmp_path)
    wr = pd.read_csv(out / "wilds_eval_runs.csv")
    row = wr[(wr.run == "lp_dinov3_vitl16_sat") & (wr.split == "test")].iloc[0]
    assert row.acc_avg == pytest.approx(0.5)
    assert row.worst_region_name != "Other"
    for f in ("per_region.csv", "per_year.csv", "per_class_drop.csv", "class_region.csv", "worst_region_classes.csv"):
        t = pd.read_csv(out / f)
        assert {"dinov3_vitl16_sat", "dinov2_vitb14"} <= set(t.backbone), f


def test_africa_sur_to_pow_rate():
    classes = ["a", SR.SUR, SR.POW]
    d = pd.DataFrame({"y": [1, 1, 1, 1, 1, 2], "pred": [2, 2, 1, 0, 2, 2],
                      "region_name": ["Africa", "Africa", "Africa", "Africa", "Europe", "Africa"]})
    r = SR.sur_pow_rates(d, classes)
    assert r["n_sur_africa"] == 4 and r["sur_to_pow_africa"] == pytest.approx(50.0)
    assert r["sur_acc_africa"] == pytest.approx(25.0)
    assert r["n_sur_elsewhere"] == 1 and r["sur_to_pow_elsewhere"] == pytest.approx(100.0)
    assert SR.sur_pow_rates(d, ["x", "y", "z"]) is None  # class names absent -> no diagnostic


def test_robust_variant_is_chosen_on_seed0_id_val_not_the_seed_mean(contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    out = tmp_path / "outputs"
    bb = "dinov3_vitl16_web"
    _backbone(out, meta, bb, lp=(0.5, 0.5), ft=(0.75, 0.5), lpft=(0.875, 0.625),
              wise={0.0: (0.5, 0.5), 1.0: (0.9375, 0.75)})  # WiSE seed 0: 15/16 > LP-FT 14/16
    for s in (1, 2):  # WiSE seeds 1-2 are poor on id_val: the seed mean (0.646) would pick LP-FT (1 seed)
        g = f"wise_lpft_{bb}_lr3e-05_s{s}"
        for a, accs in {0.0: (0.25, 0.25), 1.0: (0.5, 0.5)}.items():
            _fake_run(out, f"{g}/a{a:.1f}", meta, _ev(*accs),
                      dict(method="wise", backbone=bb, alpha=a, lr=3e-5, seed=s, ft_method="lpft", wise_group=g,
                           theta0_head_hash="h", theta1_init_head_hash="h"))
    rep = _cli(out, contract, tmp_path)
    sel = pd.read_csv(rep / "selected_wilds.csv").set_index("method")
    assert sel.loc["wise", "n_seeds"] == 3 and sel.loc["lpft", "n_seeds"] == 1
    assert sel.loc["wise", "id_val_avg"] < sel.loc["lpft", "id_val_avg"]  # the seed mean would flip it
    sc = pd.read_csv(rep / "main_scatter.csv").set_index("backbone")
    assert sc.loc[bb, "robust_method"] == "wise"
    assert sc.loc[bb, "robust_ood_avg"] == pytest.approx(sel.loc["wise", "ood_avg"])  # still the seed mean


def test_selected_csv_keeps_small_learning_rates(outputs, contract, tmp_path):
    sel = pd.read_csv(_cli(outputs, contract, tmp_path) / "selected_wilds.csv")
    assert sel[sel.method == "ft"].lr.tolist() == pytest.approx([3e-5, 3e-5])


def test_backbones_without_a_robust_variant_are_listed_not_silently_dropped(outputs, contract, tmp_path, capsys):
    meta = pd.read_parquet(contract / "metadata.parquet")
    bb = "prithvi_eo2_300m"  # LP + FT only, as in the plan
    _fake_run(outputs, f"lp_{bb}", meta, _ev(0.5, 0.5), dict(method="lp", backbone=bb, seed=0))
    _fake_run(outputs, f"ft_{bb}_lr3e-05_s0", meta, _ev(0.75, 0.5), dict(method="ft", backbone=bb, lr=3e-5, seed=0))
    rep = _cli(outputs, contract, tmp_path)
    sc = pd.read_csv(rep / "main_scatter.csv", keep_default_na=False).set_index("backbone")
    assert "LP-FT" in sc.loc[bb, "skipped"] and sc.loc["dinov3_vitl16_sat", "skipped"] == ""
    assert bb in capsys.readouterr().out


def test_africa_table_uses_full_data_settings_only(outputs, contract):
    from rft import analysis as A
    meta = pd.read_parquet(contract / "metadata.parquet")
    run = "ft_dinov3_vitl16_sat_lr3e-05_s0"
    summary = pd.DataFrame({"run": [run], "dir": [str(outputs / run)]})
    sel = pd.DataFrame([dict(backbone="dinov3_vitl16_sat", method="ft", train_subset=ts, lora_rank=lr, chosen_runs=run)
                        for ts, lr in ((0, 0), (1000, 0), (0, 8))])
    classes = ["class_0", SR.SUR, SR.POW, "class_3"]
    t = SR.africa_table(sel, summary, A.PredCache(meta), classes)
    assert len(t) == 1 and t.method.tolist() == ["ft"]


def test_report_refuses_runs_evaluated_on_a_subset(outputs, contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    m = meta[meta.split == "test"].iloc[:10]
    write_preds(outputs / "lp_dinov2_vitb14", "test", m.idx.to_numpy(), m.y.to_numpy(),
                np.eye(4, dtype=np.float32)[m.y.to_numpy()])
    with pytest.raises(ValueError, match="test"):
        _cli(outputs, contract, tmp_path)


def test_report_refuses_a_feat_norm_random_head_ft_on_a_new_backbone(outputs, contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    bad = "ft_dinov3_vitl16_web_lr3e-05_s0"   # the Session A bug: random head on L2-normalised features
    _fake_run(outputs, bad, meta, _ev(0.5, 0.5), dict(method="ft", backbone="dinov3_vitl16_web", lr=3e-5, seed=0,
                                                       feat_norm=True))
    with pytest.raises(SystemExit, match=bad):
        _cli(outputs, contract, tmp_path)
    # the fixed run (feat_norm false), feat_norm-on LP-FT / ft_zs, and old backbones with feat_norm are all fine
    import shutil
    shutil.rmtree(outputs / bad)
    _fake_run(outputs, bad + "_nfn", meta, _ev(0.5, 0.5), dict(method="ft", backbone="dinov3_vitl16_web", lr=3e-5,
                                                                seed=0, feat_norm=False))
    _fake_run(outputs, "ft_zs_clip_vitl14_lr3e-05_s0", meta, _ev(0.5, 0.5),
              dict(method="ft_zs", backbone="clip_vitl14", lr=3e-5, seed=0, feat_norm=True, init_head_hash="z"))
    _fake_run(outputs, "ft_clip_vitb16_lr3e-05_s0", meta, _ev(0.5, 0.5),
              dict(method="ft", backbone="clip_vitb16", lr=3e-5, seed=0, feat_norm=True))
    _cli(outputs, contract, tmp_path)


def test_the_africa_reweighted_ft_is_its_own_row_not_averaged_into_ft(outputs, contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    bb = "dinov3_vitl16_sat"
    _fake_run(outputs, f"ft_{bb}_lr3e-05_s0_nfn_rwrc", meta, _ev(0.25, 0.25),
              dict(method="ft", backbone=bb, lr=3e-5, seed=0, feat_norm=False, loss_weights="region_class"))
    rep = _cli(outputs, contract, tmp_path)
    sel = pd.read_csv(rep / "selected_wilds.csv")
    sel = sel[sel.backbone == bb].set_index("method")
    assert sel.loc["ft", "n_seeds"] == 2 and "_rwrc" not in sel.loc["ft", "chosen_runs"]
    assert sel.loc["ft_rwrc", "chosen_runs"] == f"ft_{bb}_lr3e-05_s0_nfn_rwrc"
    sc = pd.read_csv(rep / "main_scatter.csv").set_index("backbone")
    assert sc.loc[bb, "gain_ood_avg"] == pytest.approx(25.0)   # FT point unchanged by the reweighted run
    assert "FT (region-class reweighted) (ours)" in set(pd.read_csv(rep / "leaderboard.csv").entry)


def test_the_satlas_512_lp_is_its_own_leaderboard_row_and_the_scatter_keeps_the_default_lp(outputs, contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    bb = "dinov3_vitl16_sat"   # the fixture's backbone with every method; the row logic is backbone-agnostic
    before = pd.read_csv(_cli(outputs, contract, tmp_path / "a") / "main_scatter.csv").set_index("backbone")
    _fake_run(outputs, f"lp_{bb}_r512", meta, _ev(0.875, 0.875),
              dict(method="lp", backbone=bb, seed=0, solver="lbfgs", head_hash="r512", input_size=512))
    rep = _cli(outputs, contract, tmp_path / "b")
    sel = pd.read_csv(rep / "selected_wilds.csv")
    sel = sel[sel.backbone == bb].set_index("method")
    assert sel.loc["lp", "chosen_runs"] == f"lp_{bb}" and sel.loc["lp_r512", "chosen_runs"] == f"lp_{bb}_r512"
    sc = pd.read_csv(rep / "main_scatter.csv").set_index("backbone")
    assert sc.loc[bb, "lp_ood_avg"] == pytest.approx(before.loc[bb, "lp_ood_avg"])   # the 256 LP point
    board = pd.read_csv(rep / "leaderboard.csv")
    row = board[board.entry == "LP @512 (ours)"]
    assert len(row) == 1 and row.backbone.iloc[0] == bb and row.ood_avg.iloc[0] == pytest.approx(87.5)
    assert "LP (ours)" in set(board[board.backbone == bb].entry)
