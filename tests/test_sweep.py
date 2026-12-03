import yaml

from rft.sweep import expand


def _cfg(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(dict(
        backbone="test_vit", epochs=3, weight_decay=0.1,
        lp_head="{out_dir}/lp_test_vit{subset_tag}/head.pt",
        grids=dict(ft=dict(lr=[1e-5, 3e-5, 1e-4]), lpft=dict(lr=[3e-6, 1e-5, 3e-5])),
    )))
    return p


def test_ft_and_lpft_grids_have_equal_size(tmp_path):
    ft = expand(_cfg(tmp_path), "ft", seeds=[0])
    lpft = expand(_cfg(tmp_path), "lpft", seeds=[0])
    assert len(ft) == len(lpft) == 3


def test_expand_crosses_lr_and_seeds_with_unique_runs(tmp_path):
    jobs = expand(_cfg(tmp_path), "ft", seeds=[0, 1, 2])
    assert len(jobs) == 9
    runs = [j["run"] for j in jobs]
    assert len(set(runs)) == 9
    a = jobs[0]["argv"]
    assert a[a.index("--method") + 1] == "ft" and "--init_head" not in a
    assert a[a.index("--config") + 1].endswith("c.yaml")


def test_lpft_jobs_get_the_lp_head_and_subset_tag(tmp_path):
    jobs = expand(_cfg(tmp_path), "lpft", seeds=[0], train_subset=20000)
    a = jobs[0]["argv"]
    assert a[a.index("--init_head") + 1] == "outputs/lp_test_vit_n20000/head.pt"
    assert a[a.index("--train_subset") + 1] == "20000"
    assert jobs[0]["run"].endswith("_n20000")


def test_lr_override_restricts_grid(tmp_path):
    jobs = expand(_cfg(tmp_path), "ft", seeds=[0, 1, 2], lrs=[3e-5])
    assert len(jobs) == 3 and all("lr3e-05" in j["run"] for j in jobs)


def test_lp_head_template_uses_the_out_dir_passed_through_to_finetune(tmp_path, capsys):
    from rft.sweep import main

    jobs = main([str(_cfg(tmp_path)), "--method", "lpft", "--list", "--", "--out_dir", "/drive/outputs"])
    a = jobs[0]["argv"]
    assert a[a.index("--init_head") + 1] == "/drive/outputs/lp_test_vit/head.pt"


def test_ft_zs_jobs_start_from_the_zero_shot_head(tmp_path):
    import yaml as _y

    p = tmp_path / "z.yaml"
    p.write_text(_y.safe_dump(dict(backbone="clip_vitb16", zs_head="{out_dir}/zeroshot_clip_vitb16/head.pt",
                                   grids=dict(ft_zs=dict(lr=[1e-5, 3e-5])))))
    jobs = expand(p, "ft_zs", seeds=[0])
    a = jobs[0]["argv"]
    assert a[a.index("--method") + 1] == "ft_zs"
    assert a[a.index("--init_head") + 1] == "outputs/zeroshot_clip_vitb16/head.pt"
    assert jobs[0]["run"].startswith("ft_zs_")
