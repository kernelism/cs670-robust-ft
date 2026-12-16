import json

import pytest
import torch

from rft.finetune import main as finetune_main
from rft.finetune import make_lr_lambda, setup_model
from rft.models import build_classifier, save_head

EVAL = ["id_val", "test"]


def _args(contract, tmp_path, run, *extra):
    return [
        "--backbone", "test_vit", "--data_dir", str(contract), "--run", run,
        "--out_dir", str(tmp_path / "outputs"), "--ckpt_dir", str(tmp_path / "ckpt"),
        "--num_classes", "4", "--device", "cpu", "--num_workers", "0",
        "--lr", "1e-3", "--epochs", "2", "--batch_size", "8", "--effective_batch", "16",
        "--warmup_steps", "1", "--eval_splits", *EVAL, *extra,
    ]


def _weights(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def test_ft_writes_checkpoints_preds_and_run_metadata(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "ft"))
    ck = tmp_path / "ckpt" / "ft"
    for f in ["best.pt", "final.pt"]:
        assert (ck / f).exists()
    assert not (ck / "last.pt").exists()  # resume state (weights + AdamW, ~1 GB for ViT-B) dropped once done
    out = tmp_path / "outputs" / "ft"
    for s in EVAL:
        assert (out / f"preds_{s}.parquet").exists()
    meta = json.loads((out / "run.json").read_text())
    assert meta["method"] == "ft" and meta["status"] == "done"
    assert len(meta["history"]) == 2 and meta["best_epoch"] in (1, 2)
    assert meta["effective_batch"] == 16 and meta["accum_steps"] == 2


def test_lpft_model_starts_from_the_lp_head(tmp_path):
    torch.manual_seed(0)
    w, b = torch.randn(4, 64), torch.randn(4)
    p = save_head(tmp_path / "h.pt", w, b, backbone="test_vit")
    m = setup_model(dict(backbone="test_vit", num_classes=4, init_head=str(p), seed=0))
    assert torch.equal(m.head.weight.data, w) and torch.equal(m.head.bias.data, b)


def test_ft_head_is_random_and_seeded():
    a = setup_model(dict(backbone="test_vit", num_classes=4, init_head=None, seed=0))
    b = setup_model(dict(backbone="test_vit", num_classes=4, init_head=None, seed=0))
    c = setup_model(dict(backbone="test_vit", num_classes=4, init_head=None, seed=1))
    assert torch.equal(a.head.weight, b.head.weight) and not torch.equal(a.head.weight, c.head.weight)
    assert torch.equal(a.backbone.patch_embed.proj.weight, c.backbone.patch_embed.proj.weight)  # same "pretrained" init


def test_resume_after_killed_session_matches_uninterrupted(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "straight"))
    finetune_main(_args(contract, tmp_path, "resumed", "--stop_after_epochs", "1"))
    first = json.loads((tmp_path / "outputs" / "resumed" / "run.json").read_text())
    assert first["status"] == "incomplete" and not (tmp_path / "ckpt" / "resumed" / "final.pt").exists()
    finetune_main(_args(contract, tmp_path, "resumed"))
    a = _weights(tmp_path / "ckpt" / "straight" / "final.pt")
    b = _weights(tmp_path / "ckpt" / "resumed" / "final.pt")
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k


def test_finished_run_is_not_retrained(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "once", "--epochs", "1"))
    t = (tmp_path / "ckpt" / "once" / "final.pt").stat().st_mtime_ns
    finetune_main(_args(contract, tmp_path, "once", "--epochs", "1"))
    assert (tmp_path / "ckpt" / "once" / "final.pt").stat().st_mtime_ns == t


@pytest.mark.parametrize("micro", ["8", "4"])
def test_grad_accumulation_keeps_effective_batch(contract, tmp_path, micro):
    base = _args(contract, tmp_path, "full", "--epochs", "1", "--batch_size", "16")
    finetune_main(base)
    finetune_main(_args(contract, tmp_path, f"micro{micro}", "--epochs", "1", "--batch_size", micro))
    a = _weights(tmp_path / "ckpt" / "full" / "final.pt")
    b = _weights(tmp_path / "ckpt" / f"micro{micro}" / "final.pt")
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5), k


def test_effective_batch_must_be_a_multiple_of_micro_batch(contract, tmp_path):
    with pytest.raises(SystemExit):
        finetune_main(_args(contract, tmp_path, "bad", "--batch_size", "6"))


def test_lr_schedule_warms_up_then_cosine_decays():
    f = make_lr_lambda(warmup=10, total=110)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.5, abs=0.02)
    assert f(109) < 0.01


def test_keep_last_keeps_the_resume_state(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "kl", "--epochs", "1", "--keep_last"))
    assert (tmp_path / "ckpt" / "kl" / "last.pt").exists()


def _lp_head(tmp_path, feat_norm=False):
    torch.manual_seed(0)
    return save_head(tmp_path / "lp" / "head.pt", torch.randn(4, 64) * 0.1, torch.zeros(4), backbone="test_vit",
                     feat_norm=feat_norm)


def test_init_head_without_explicit_method_is_an_error(contract, tmp_path):
    with pytest.raises(SystemExit, match="--method"):
        finetune_main([a for a in _args(contract, tmp_path, "x") if True] + ["--init_head", str(_lp_head(tmp_path))])


def test_ft_with_init_head_is_an_error(contract, tmp_path):
    with pytest.raises(SystemExit, match="random head"):
        finetune_main(_args(contract, tmp_path, "x", "--method", "ft", "--init_head", str(_lp_head(tmp_path))))


def test_lpft_without_init_head_is_an_error(contract, tmp_path):
    with pytest.raises(SystemExit, match="--init_head"):
        finetune_main(_args(contract, tmp_path, "x", "--method", "lpft"))


def test_init_head_path_and_hash_are_recorded(contract, tmp_path):
    from rft.models import head_hash

    head = _lp_head(tmp_path)
    finetune_main(_args(contract, tmp_path, "lpft", "--epochs", "1", "--method", "lpft", "--init_head", str(head)))
    meta = json.loads((tmp_path / "outputs" / "lpft" / "run.json").read_text())
    best = torch.load(tmp_path / "ckpt" / "lpft" / "best.pt", weights_only=False)
    assert meta["init_head"] == str(head) and meta["init_head_hash"] == head_hash(head)
    assert best["init_head"] == str(head) and best["init_head_hash"] == head_hash(head)


def test_zero_shot_start_is_its_own_method(contract, tmp_path):
    head = _lp_head(tmp_path, feat_norm=True)
    finetune_main(_args(contract, tmp_path, "zs", "--epochs", "1", "--method", "ft_zs", "--init_head", str(head)))
    meta = json.loads((tmp_path / "outputs" / "zs" / "run.json").read_text())
    assert meta["method"] == "ft_zs"
    assert torch.load(tmp_path / "ckpt" / "zs" / "best.pt", weights_only=False)["feat_norm"] is True


def test_done_run_with_a_different_config_is_refused(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "r", "--epochs", "1"))
    with pytest.raises(SystemExit, match="lr"):
        finetune_main(_args(contract, tmp_path, "r", "--epochs", "1", "--lr", "5e-4"))


def test_resume_with_a_different_config_is_refused(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "r", "--stop_after_epochs", "1"))
    with pytest.raises(SystemExit, match="weight_decay"):
        finetune_main(_args(contract, tmp_path, "r", "--weight_decay", "0.5"))


def test_resume_may_change_the_micro_batch(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "r", "--stop_after_epochs", "1"))
    out = finetune_main(_args(contract, tmp_path, "r", "--batch_size", "4"))
    assert out["status"] == "done"


def test_deadline_reached_uses_the_recent_epoch_time():
    from rft.finetune import deadline_reached

    hist = [dict(seconds=100.0)]
    assert not deadline_reached(1000.0, None, hist)
    assert deadline_reached(1000.0, 1000.0, [])           # already past: stop even with no estimate
    assert not deadline_reached(1000.0, 1200.0, [])       # no estimate yet: start the first epoch
    assert not deadline_reached(1000.0, 1111.0, hist)     # 1.1 x 100 s fits
    assert deadline_reached(1000.0, 1109.0, hist)         # it does not


def test_absolute_deadline_stops_cleanly_and_the_run_resumes(contract, tmp_path):
    import time

    finetune_main(_args(contract, tmp_path, "dl", "--stop_after_epochs", "1"))
    out = finetune_main(_args(contract, tmp_path, "dl", "--deadline", f"{time.time() - 1:.0f}"))
    meta = json.loads((tmp_path / "outputs" / "dl" / "run.json").read_text())
    assert out["status"] == meta["status"] == "incomplete"
    assert meta["stop_reason"] == "deadline" and meta["epoch"] == 1
    assert (tmp_path / "ckpt" / "dl" / "last.pt").exists() and not (tmp_path / "ckpt" / "dl" / "final.pt").exists()
    done = finetune_main(_args(contract, tmp_path, "dl", "--deadline", f"{time.time() + 3600:.0f}"))
    assert done["status"] == "done"
    assert json.loads((tmp_path / "outputs" / "dl" / "run.json").read_text())["stop_reason"] is None


def _auto_warmup_args(contract, tmp_path, run, *extra):
    """_args without --warmup_steps, i.e. warmup_steps=None (auto), as configs/dinov2_vitb14.yaml sets."""
    a = _args(contract, tmp_path, run, *extra)
    i = a.index("--warmup_steps")
    return a[:i] + a[i + 2:]


def test_auto_warmup_matches_its_resolved_value_in_a_done_run_json():
    from rft.finetune import config_mismatch
    # (76900 // 32) // 4 = 600 steps/epoch x 5 epochs = 3000 total -> auto warmup min(500, 300) = 300
    saved = dict(backbone="b", epochs=5, effective_batch=128, batch_size=32, warmup_steps=300, n_train=76900)
    requested = dict(backbone="b", epochs=5, effective_batch=128, batch_size=32, warmup_steps=None)
    assert config_mismatch(saved, requested, n_train=saved["n_train"]) == []
    assert config_mismatch(saved, dict(requested, warmup_steps=500), n_train=saved["n_train"]) == ["warmup_steps"]


def test_done_run_with_auto_warmup_is_skipped_on_rerun(contract, tmp_path):
    finetune_main(_auto_warmup_args(contract, tmp_path, "auto", "--epochs", "1"))
    t = (tmp_path / "ckpt" / "auto" / "final.pt").stat().st_mtime_ns
    assert isinstance(json.loads((tmp_path / "outputs" / "auto" / "run.json").read_text())["warmup_steps"], int)
    out = finetune_main(_auto_warmup_args(contract, tmp_path, "auto", "--epochs", "1"))
    assert out["status"] == "done"
    assert (tmp_path / "ckpt" / "auto" / "final.pt").stat().st_mtime_ns == t


def test_done_run_with_auto_warmup_refuses_a_different_explicit_warmup(contract, tmp_path):
    finetune_main(_auto_warmup_args(contract, tmp_path, "auto", "--epochs", "1"))
    resolved = json.loads((tmp_path / "outputs" / "auto" / "run.json").read_text())["warmup_steps"]
    with pytest.raises(SystemExit, match="warmup_steps"):
        finetune_main(_auto_warmup_args(contract, tmp_path, "auto", "--epochs", "1",
                                        "--warmup_steps", str(resolved + 7)))


def test_resume_with_auto_warmup_refuses_a_different_explicit_warmup(contract, tmp_path):
    finetune_main(_auto_warmup_args(contract, tmp_path, "r", "--stop_after_epochs", "1"))
    resolved = json.loads((tmp_path / "outputs" / "r" / "run.json").read_text())["warmup_steps"]
    with pytest.raises(SystemExit, match="warmup_steps"):
        finetune_main(_auto_warmup_args(contract, tmp_path, "r", "--warmup_steps", str(resolved + 7)))
    out = finetune_main(_auto_warmup_args(contract, tmp_path, "r"))
    assert out["status"] == "done"


# ---- matched-recipe switches: aug, feat_norm, keep, loss_weights, warmup ---------------------------
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _run_json(tmp_path, run):
    return json.loads((tmp_path / "outputs" / run / "run.json").read_text())


def test_new_recipe_keys_default_to_the_old_behaviour(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "d", "--epochs", "1"))
    meta = _run_json(tmp_path, "d")
    assert (meta["aug"], meta["feat_norm"], meta["keep"], meta["loss_weights"]) == ("flip", False, "best", "none")
    assert meta["eval_ckpt"] == "best.pt" and meta["input_size"] == 224
    assert (tmp_path / "ckpt" / "d" / "best.pt").exists()


def test_matched_recipe_run_records_every_key_and_evaluates_the_last_epoch(contract, tmp_path):
    from rft.evaluate import main as eval_main

    head = _lp_head(tmp_path, feat_norm=True)
    finetune_main(_args(contract, tmp_path, "m", "--method", "lpft", "--init_head", str(head), "--aug", "rrc",
                        "--feat_norm", "--keep", "last", "--loss_weights", "region_class", "--warmup_steps", "300"))
    meta = _run_json(tmp_path, "m")
    assert (meta["aug"], meta["feat_norm"], meta["keep"], meta["loss_weights"]) == ("rrc", True, "last",
                                                                                     "region_class")
    assert meta["warmup_steps"] == 300 and meta["eval_ckpt"] == "final.pt" and meta["eval_epoch"] == 2
    assert meta["model_feat_norm"] is True
    assert 0 < meta["loss_weight_min"] <= 1 <= meta["loss_weight_max"] <= 10
    assert (tmp_path / "outputs" / "m" / "loss_weights.csv").exists()
    ck = tmp_path / "ckpt" / "m"
    assert (ck / "final.pt").exists() and not (ck / "best.pt").exists()  # nothing can pick the wrong epoch
    final = torch.load(ck / "final.pt", weights_only=False)
    assert final["feat_norm"] is True and final["keep"] == "last"
    eval_main(["--backbone", "test_vit", "--ckpt", str(ck / "final.pt"), "--run", "chk",
               "--out_dir", str(tmp_path / "outputs"), "--data_dir", str(contract), "--num_classes", "4",
               "--device", "cpu", "--num_workers", "0", "--splits", "test"])
    a = pd.read_parquet(tmp_path / "outputs" / "m" / "preds_test.parquet")
    b = pd.read_parquet(tmp_path / "outputs" / "chk" / "preds_test.parquet")
    assert np.allclose(np.stack(a.logits), np.stack(b.logits), atol=1e-5)


def test_feat_norm_ft_normalises_features_for_a_random_head(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "fn", "--epochs", "1", "--feat_norm"))
    assert torch.load(tmp_path / "ckpt" / "fn" / "best.pt", weights_only=False)["feat_norm"] is True
    m = setup_model(dict(backbone="test_vit", num_classes=4, init_head=None, seed=0, feat_norm=True))
    assert m.feat_norm is True


def test_feat_norm_lpft_refuses_a_head_fit_without_feat_norm(contract, tmp_path):
    head = _lp_head(tmp_path, feat_norm=False)
    with pytest.raises(SystemExit, match="feat_norm"):
        finetune_main(_args(contract, tmp_path, "x", "--method", "lpft", "--init_head", str(head), "--feat_norm"))


def test_feat_norm_false_keeps_the_old_zero_shot_head_behaviour(contract, tmp_path):
    head = _lp_head(tmp_path, feat_norm=True)
    finetune_main(_args(contract, tmp_path, "zs", "--epochs", "1", "--method", "ft_zs", "--init_head", str(head)))
    assert _run_json(tmp_path, "zs")["feat_norm"] is False
    assert _run_json(tmp_path, "zs")["model_feat_norm"] is True


@pytest.mark.parametrize("flag,key", [(["--aug", "rrc"], "aug"), (["--feat_norm"], "feat_norm"),
                                      (["--keep", "last"], "keep"),
                                      (["--loss_weights", "region_class"], "loss_weights")])
def test_a_changed_recipe_key_is_refused_on_a_done_run(contract, tmp_path, flag, key):
    finetune_main(_args(contract, tmp_path, "r", "--epochs", "1"))
    with pytest.raises(SystemExit, match=key):
        finetune_main(_args(contract, tmp_path, "r", "--epochs", "1", *flag))


def test_a_changed_recipe_key_is_refused_on_resume(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "r", "--stop_after_epochs", "1"))
    with pytest.raises(SystemExit, match="aug"):
        finetune_main(_args(contract, tmp_path, "r", "--aug", "rrc"))


def test_run_json_from_before_the_recipe_keys_still_counts_as_the_default_recipe():
    from rft.finetune import config_mismatch

    old = dict(backbone="b", method="ft", lr=3e-5, warmup_steps=10)
    assert config_mismatch(old, dict(old, aug="flip", feat_norm=False, keep="best", loss_weights="none")) == []
    assert config_mismatch(old, dict(old, aug="rrc")) == ["aug"]


def test_explicit_warmup_is_honoured_even_when_longer_than_the_run(contract, tmp_path):
    from rft.finetune import make_lr_lambda

    finetune_main(_args(contract, tmp_path, "w", "--warmup_steps", "300"))
    meta = _run_json(tmp_path, "w")
    assert meta["warmup_steps"] == 300 and meta["total_steps"] == 6
    assert meta["history"][-1]["lr_end"] == pytest.approx(1e-3 * make_lr_lambda(300, 6)(6))


def test_region_class_weights_are_clipped_inverse_cell_frequencies_with_mean_one():
    from rft.finetune import region_class_weights

    # cells (region, y): (0,0) x 400, (0,1) x 100, (1,0) x 20, (1,1) x 1
    counts = {(0, 0): 400, (0, 1): 100, (1, 0): 20, (1, 1): 1}
    rows = [(r, y) for (r, y), n in counts.items() for _ in range(n)]
    meta = pd.DataFrame(dict(idx=np.arange(len(rows)) * 2 + 5, region=[r for r, _ in rows], y=[y for _, y in rows]))
    w, info = region_class_weights(meta, clip=10.0)
    assert list(w.index) == list(meta.idx)
    assert w.mean() == pytest.approx(1.0, abs=1e-9) and w.max() <= 10.0 + 1e-9
    per_cell = meta.assign(w=w.to_numpy()).groupby(["region", "y"]).w.agg(["min", "max"])
    assert (per_cell["min"] == per_cell["max"]).all()  # one weight per cell
    cw = per_cell["min"]
    assert cw[(1, 1)] == pytest.approx(10.0)  # the 1-example cell is clipped
    for a, b in [((0, 0), (0, 1)), ((0, 1), (1, 0))]:  # unclipped cells: weight ~ 1 / count
        assert cw[a] * counts[a] == pytest.approx(cw[b] * counts[b])
    assert info["min"] == pytest.approx(cw.min()) and info["max"] == pytest.approx(10.0)
    assert info["n_cells"] == 4 and info["clip"] == 10.0


def test_weighted_loss_composes_with_grad_accumulation(contract, tmp_path):
    lw = ["--loss_weights", "region_class", "--epochs", "1"]
    finetune_main(_args(contract, tmp_path, "w16", *lw, "--batch_size", "16"))
    finetune_main(_args(contract, tmp_path, "w4", *lw, "--batch_size", "4"))
    finetune_main(_args(contract, tmp_path, "plain", "--epochs", "1", "--batch_size", "16"))
    a = _weights(tmp_path / "ckpt" / "w16" / "final.pt")
    b = _weights(tmp_path / "ckpt" / "w4" / "final.pt")
    c = _weights(tmp_path / "ckpt" / "plain" / "final.pt")
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5), k
    assert not all(torch.allclose(a[k], c[k], atol=1e-6) for k in a)  # the weights change training


def test_reweighted_runs_get_their_own_default_name():
    from rft.finetune import default_run_name

    base = dict(method="ft", backbone="b", lr=3e-5, seed=0)
    assert default_run_name(base) == "ft_b_lr3e-05_s0"
    assert default_run_name(dict(base, loss_weights="none")) == "ft_b_lr3e-05_s0"
    assert default_run_name(dict(base, loss_weights="region_class")) == "ft_b_lr3e-05_s0_rwrc"


def test_bad_recipe_values_in_a_config_are_rejected(tmp_path):
    from rft.finetune import resolve_cfg

    for bad in ("aug: crop", "keep: middle", "loss_weights: class"):
        p = tmp_path / "c.yaml"
        p.write_text(f"backbone: test_vit\n{bad}\n")
        with pytest.raises(SystemExit):
            resolve_cfg(["--config", str(p)])


def test_matched_recipe_resume_matches_uninterrupted(contract, tmp_path):
    head = _lp_head(tmp_path, feat_norm=True)
    rec = ["--method", "lpft", "--init_head", str(head), "--aug", "rrc", "--feat_norm", "--keep", "last",
           "--loss_weights", "region_class", "--warmup_steps", "300"]
    finetune_main(_args(contract, tmp_path, "straight", *rec))
    finetune_main(_args(contract, tmp_path, "resumed", *rec, "--stop_after_epochs", "1"))
    finetune_main(_args(contract, tmp_path, "resumed", *rec))
    a = _weights(tmp_path / "ckpt" / "straight" / "final.pt")
    b = _weights(tmp_path / "ckpt" / "resumed" / "final.pt")
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k
    assert _run_json(tmp_path, "resumed")["loss_weight_max"] == _run_json(tmp_path, "straight")["loss_weight_max"]


def test_the_last_epoch_must_leave_time_for_the_final_four_split_eval_and_save():
    from rft.finetune import FINAL_EVAL_FALLBACK_S, deadline_reached, final_eval_seconds

    hist = [dict(seconds=100.0)]
    assert not deadline_reached(1000.0, 1111.0, hist, final_eval_s=0.0)
    assert deadline_reached(1000.0, 1111.0, hist, final_eval_s=60.0)    # epoch fits, epoch + final eval does not
    assert not deadline_reached(1000.0, 1200.0, hist, final_eval_s=60.0)
    assert deadline_reached(1000.0, 1800.0, [], final_eval_s=900.0)     # no epoch timed: the eval alone overruns
    # estimate: id_val eval rate of the last epoch x the eval images (+25 %, + save margin); 15 min without one
    assert final_eval_seconds([dict(seconds=100.0)], n_eval=4000, n_id_val=1000) == FINAL_EVAL_FALLBACK_S == 900
    est = final_eval_seconds([dict(seconds=100.0, eval_seconds=10.0)], n_eval=4000, n_id_val=1000)
    assert est == pytest.approx(1.25 * 40.0 + 120.0)
