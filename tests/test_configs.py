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
    assert (cfg["aug"], cfg["feat_norm"], cfg["keep"], cfg["loss_weights"]) == ("rrc", True, "last", "none")
    assert cfg["seed"] == 0 and cfg["batch_size"] in (16, 32)
    y = load_yaml(p)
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
    assert [j["run"] for j in jobs] == ["ft_satlas_swinv2b_lr3e-05_s0_rwrc"]
    out = capsys.readouterr().out
    assert "--run ft_satlas_swinv2b_lr3e-05_s0_rwrc" in out and "--loss_weights region_class" in out
    plain = sweep_main([cfg, "--method", "ft", "--list"])
    assert [j["run"] for j in plain] == ["ft_satlas_swinv2b_lr3e-05_s0"]
