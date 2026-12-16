from pathlib import Path

import pytest

from rft.finetune import resolve_cfg
from rft.sweep import expand
from rft.utils import load_yaml

ROOT = Path(__file__).resolve().parents[1]
OLD = ("dinov2_vitb14", "clip_vitb16")
NEW = ("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m", "clip_vitl14",
       "skyclip_vitl14", "remoteclip_vitl14")
CLIPS = ("clip_vitl14", "skyclip_vitl14", "remoteclip_vitl14")


def test_shipped_configs_have_equal_ft_and_lpft_grids_and_load():
    for p in (ROOT / "configs").glob("*.yaml"):
        assert len(expand(p, "ft")) == len(expand(p, "lpft")) >= 1
        cfg = resolve_cfg(["--config", str(p)])
        assert cfg["effective_batch"] % cfg["batch_size"] == 0
        assert cfg["weight_decay"] == 0.1 and cfg["epochs"] >= 1


def test_old_configs_keep_their_recipe():
    for key in OLD:
        p = ROOT / "configs" / f"{key}.yaml"
        assert len(expand(p, "ft")) == 3
        cfg = resolve_cfg(["--config", str(p)])
        assert (cfg["aug"], cfg["feat_norm"], cfg["keep"], cfg["loss_weights"]) == ("flip", False, "best", "none")
        assert cfg["warmup_steps"] is None
        y = load_yaml(p)
        assert "lp_solver" not in y and "wise_alphas" not in y


@pytest.mark.parametrize("key", NEW)
def test_new_backbone_configs_use_the_matched_recipe(key):
    p = ROOT / "configs" / f"{key}.yaml"
    cfg = resolve_cfg(["--config", str(p)])  # no backbone is built: works before Task 1's loaders exist
    assert cfg["backbone"] == key
    assert cfg["lr"] == 3e-5 and cfg["weight_decay"] == 0.1 and cfg["warmup_steps"] == 300
    assert cfg["effective_batch"] == 128 and cfg["epochs"] == 5 and cfg["grad_clip"] == 1.0
    # the config default method is ft (random head): it runs without feature normalisation (ft_feat_norm)
    assert (cfg["method"], cfg["aug"], cfg["feat_norm"], cfg["keep"], cfg["loss_weights"]) == (
        "ft", "rrc", False, "last", "none")
    assert cfg["seed"] == 0 and cfg["batch_size"] in (16, 32)
    y = load_yaml(p)
    assert y["feat_norm"] is True and y["ft_feat_norm"] is False
    assert y["lp_solver"] == "lbfgs"
    assert y["wise_alphas"] == [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1]
    for method in ("ft", "lpft") + (("ft_zs",) if key in CLIPS else ()):
        jobs = expand(p, method)
        assert len(jobs) == 1 and jobs[0]["argv"][jobs[0]["argv"].index("--lr") + 1] == "3e-05"
    assert ("ft_zs" in y["grids"]) == (key in CLIPS)


def test_backbone_spec_is_defined_once():
    """The Task-2 stub and Task 1's real backbone_spec must never both survive a merge."""
    src = (ROOT / "rft" / "models.py").read_text()
    assert src.count("def backbone_spec(") == 1


def test_sweep_names_a_reweighted_config_like_finetune_does(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("backbone: b\nloss_weights: region_class\ngrids: {ft: {lr: [3.0e-5]}}\n")
    assert expand(p, "ft")[0]["run"] == "ft_b_lr3e-05_s0_rwrc"


def test_sweep_names_a_reweighted_run_from_the_extra_args(capsys):
    from rft.sweep import main as sweep_main

    cfg = str(ROOT / "configs" / "satlas_swinv2b.yaml")
    jobs = sweep_main([cfg, "--method", "ft", "--list", "--", "--loss_weights", "region_class"])
    assert [j["run"] for j in jobs] == ["ft_satlas_swinv2b_lr3e-05_s0_nfn_rwrc"]
    out = capsys.readouterr().out
    assert "--run ft_satlas_swinv2b_lr3e-05_s0_nfn_rwrc" in out and "--loss_weights region_class" in out
    plain = sweep_main([cfg, "--method", "ft", "--list"])
    assert [j["run"] for j in plain] == ["ft_satlas_swinv2b_lr3e-05_s0_nfn"]


# ---- random-head FT runs without feature normalisation on the new backbones (ft_feat_norm) ------------------
def _head(tmp_path, feat_norm=True):
    import torch
    from rft.models import save_head

    return str(save_head(tmp_path / "head.pt", torch.zeros(62, 4), torch.zeros(62), backbone="b", feat_norm=feat_norm))


def _name(argv):
    from rft.finetune import default_run_name

    return default_run_name(resolve_cfg(argv))


@pytest.mark.parametrize("key", NEW)
def test_random_head_ft_resolves_feat_norm_false_on_new_configs_and_gets_the_nfn_name(key):
    p = str(ROOT / "configs" / f"{key}.yaml")
    cfg = resolve_cfg(["--config", p, "--method", "ft"])
    assert cfg["feat_norm"] is False
    assert _name(["--config", p, "--method", "ft"]) == f"ft_{key}_lr3e-05_s0_nfn"
    assert _name(["--config", p, "--method", "ft", "--loss_weights", "region_class"]) == f"ft_{key}_lr3e-05_s0_nfn_rwrc"
    assert _name(["--config", p, "--method", "ft", "--seed", "2"]) == f"ft_{key}_lr3e-05_s2_nfn"
    # an explicit CLI flag still wins (and --feat_norm reproduces the old run's name)
    on = resolve_cfg(["--config", p, "--method", "ft", "--feat_norm"])
    assert on["feat_norm"] is True and _name(["--config", p, "--method", "ft", "--feat_norm"]) == f"ft_{key}_lr3e-05_s0"


@pytest.mark.parametrize("key", NEW)
def test_lpft_and_ft_zs_keep_feat_norm_on_new_configs(key, tmp_path):
    p = str(ROOT / "configs" / f"{key}.yaml")
    head = _head(tmp_path)
    for m in ("lpft", "ft_zs"):
        cfg = resolve_cfg(["--config", p, "--method", m, "--init_head", head])
        assert cfg["feat_norm"] is True
        assert _name(["--config", p, "--method", m, "--init_head", head]) == f"{m}_{key}_lr3e-05_s0"
    off = resolve_cfg(["--config", p, "--method", "lpft", "--init_head", head, "--no-feat_norm"])
    assert off["feat_norm"] is False   # explicit CLI override
    assert _name(["--config", p, "--method", "lpft", "--init_head", head, "--no-feat_norm"]) == f"lpft_{key}_lr3e-05_s0"


@pytest.mark.parametrize("key", OLD)
def test_old_configs_resolve_and_name_ft_exactly_as_before(key, tmp_path):
    p = str(ROOT / "configs" / f"{key}.yaml")
    assert "ft_feat_norm" not in load_yaml(p)
    for lr in ("1e-05", "3e-05", "0.0001"):
        argv = ["--config", p, "--method", "ft", "--lr", lr]
        assert resolve_cfg(argv)["feat_norm"] is False
        assert _name(argv) == f"ft_{key}_lr{float(lr):g}_s0"
        assert _name(argv + ["--loss_weights", "region_class"]) == f"ft_{key}_lr{float(lr):g}_s0_rwrc"
        assert _name(argv + ["--no-feat_norm"]) == f"ft_{key}_lr{float(lr):g}_s0"
    assert [j["run"] for j in expand(p, "ft")] == [f"ft_{key}_lr{lr:g}_s0" for lr in (1e-5, 3e-5, 1e-4)]
    head = _head(tmp_path, feat_norm=False)
    assert resolve_cfg(["--config", p, "--method", "lpft", "--init_head", head])["feat_norm"] is False


@pytest.mark.parametrize("key", NEW)
def test_finetune_sweep_and_kaggle_stages_agree_on_the_ft_run_name(key):
    from rft import kaggle_stages as ks
    from rft.sweep import main as sweep_main

    p = str(ROOT / "configs" / f"{key}.yaml")
    for seed in (0, 1):
        for lw in (None, "region_class"):
            extra = ["--loss_weights", lw] if lw else []
            fin = _name(["--config", p, "--method", "ft", "--seed", str(seed), *extra])
            sw = expand(p, "ft", seeds=(seed,), loss_weights=lw)[0]["run"]
            sw_cli = sweep_main([p, "--method", "ft", "--seeds", str(seed), "--list", "--", *extra])[0]["run"]
            assert fin == sw == sw_cli == ks.run_name(key, "ft", seed, lw)
            assert fin.endswith("_nfn_rwrc" if lw else "_nfn")
    # sweep forwards an explicit --feat_norm after `--` and names the run as finetune would
    assert sweep_main([p, "--method", "ft", "--list", "--", "--feat_norm"])[0]["run"] == f"ft_{key}_lr3e-05_s0"
    assert ks.run_name(key, "lpft") == expand(p, "lpft")[0]["run"] == f"lpft_{key}_lr3e-05_s0"
