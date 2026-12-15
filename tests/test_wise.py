import json

import numpy as np
import pandas as pd
import pytest
import torch

from rft.models import apply_lora, build_classifier, merged_state_dict, save_head
from rft.wise import ALPHAS, interpolate, theta0_state
from rft.wise import main as wise_main


def _sds():
    torch.manual_seed(0)
    a = build_classifier("test_vit", num_classes=4).state_dict()
    b = {k: v + torch.randn_like(v) if v.is_floating_point() else v.clone() for k, v in a.items()}
    return a, b


def test_alpha_grid_is_0_to_1_in_tenths():
    assert ALPHAS == pytest.approx([i / 10 for i in range(11)])


def test_alpha0_is_theta0_and_alpha1_is_theta1():
    a, b = _sds()
    s0, s1 = interpolate(a, b, 0.0), interpolate(a, b, 1.0)
    assert all(torch.equal(s0[k], a[k]) for k in a)
    assert all(torch.equal(s1[k], b[k]) for k in a)


def test_midpoint_is_the_average_of_every_param_including_head():
    a, b = _sds()
    s = interpolate(a, b, 0.5)
    for k in a:
        assert torch.allclose(s[k], (a[k] + b[k]) / 2, atol=1e-6), k
    assert "head.weight" in s and "backbone.blocks.0.attn.qkv.weight" in s


def test_mismatched_state_dicts_are_rejected():
    a, b = _sds()
    b.pop("head.bias")
    with pytest.raises(ValueError):
        interpolate(a, b, 0.5)


def test_lora_run_interpolates_merged_weights():
    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4)
    theta0 = merged_state_dict(m)
    apply_lora(m, rank=2)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.1)
    theta1 = merged_state_dict(m)
    mod = m.backbone.blocks[1].attn.proj
    dW = mod.scale * mod.lora_B @ mod.lora_A
    s = interpolate(theta0, theta1, 0.3)
    assert torch.allclose(s["backbone.blocks.1.attn.proj.weight"], theta0["backbone.blocks.1.attn.proj.weight"] + 0.3 * dW, atol=1e-6)


def test_theta0_is_pretrained_backbone_plus_lp_head(tmp_path):
    w, b = torch.randn(4, 64), torch.randn(4)
    head = save_head(tmp_path / "h.pt", w, b, backbone="test_vit")
    sd, feat_norm = theta0_state("test_vit", 4, head)
    ref = build_classifier("test_vit", num_classes=4).state_dict()
    assert torch.equal(sd["head.weight"], w) and torch.equal(sd["head.bias"], b)
    assert torch.equal(sd["backbone.cls_token"], ref["backbone.cls_token"])
    assert feat_norm is False


def _theta1(tmp_path, head, method="lpft", init_hash=None):
    from rft.models import head_hash

    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4)
    sd = {k: v + 0.05 * torch.randn_like(v) for k, v in m.state_dict().items()}
    ck = tmp_path / f"best_{method}.pt"
    torch.save(dict(model=sd, feat_norm=False, backbone="test_vit", method=method, lr=1e-5, seed=0,
                    init_head=str(head), init_head_hash=init_hash or head_hash(head)), ck)
    return ck


def _head(tmp_path, name="lp"):
    torch.manual_seed(1)
    return save_head(tmp_path / name / "head.pt", torch.randn(4, 64), torch.randn(4), backbone="test_vit")


def _wise(contract, out, head, ck, *extra):
    wise_main(["--backbone", "test_vit", "--lp_head", str(head), "--ft_ckpt", str(ck), "--run", "wise",
               "--out_dir", str(out), "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu",
               "--num_workers", "0", "--alphas", "0", "0.5", "1", "--eval_splits", "id_val", "test", *extra])


def test_wise_cli_writes_preds_per_alpha_and_endpoints_match(contract, tmp_path):
    head = _head(tmp_path)
    ck = _theta1(tmp_path, head)
    out = tmp_path / "outputs"
    _wise(contract, out, head, ck)
    for a in ["a0.0", "a0.5", "a1.0"]:
        assert (out / "wise" / a / "preds_test.parquet").exists()
        meta = json.loads((out / "wise" / a / "run.json").read_text())
        assert meta["method"] == "wise" and meta["ft_method"] == "lpft"
        assert meta["theta0_head_hash"] == meta["theta1_init_head_hash"]
    # alpha=1 equals evaluating theta1 directly
    from rft.evaluate import main as eval_main
    eval_main(["--backbone", "test_vit", "--ckpt", str(ck), "--run", "theta1", "--out_dir", str(out),
               "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu", "--num_workers", "0",
               "--splits", "test"])
    p1 = pd.read_parquet(out / "wise" / "a1.0" / "preds_test.parquet")
    q1 = pd.read_parquet(out / "theta1" / "preds_test.parquet")
    assert np.allclose(np.stack(p1.logits), np.stack(q1.logits), atol=1e-5)


def test_theta1_from_a_different_head_is_refused_unless_overridden(contract, tmp_path):
    head, other = _head(tmp_path), _head(tmp_path, "other")
    with torch.no_grad():
        save_head(other, torch.zeros(4, 64), torch.zeros(4), backbone="test_vit")
    ck = _theta1(tmp_path, other)
    with pytest.raises(SystemExit, match="init_head"):
        _wise(contract, tmp_path / "o", head, ck)
    _wise(contract, tmp_path / "o", head, ck, "--allow_head_mismatch")
    assert (tmp_path / "o" / "wise" / "a0.5" / "preds_test.parquet").exists()


def test_zero_shot_start_wise_is_labelled_wise_zs(contract, tmp_path):
    head = _head(tmp_path, "zs")
    ck = _theta1(tmp_path, head, method="ft_zs")
    _wise(contract, tmp_path / "o", head, ck)
    assert json.loads((tmp_path / "o" / "wise" / "a0.5" / "run.json").read_text())["method"] == "wise_zs"


def _lp_preds(contract, head, random=False):
    """LP-run preds next to the head, as linear_probe writes them."""
    from rft.evaluate import main as eval_main, write_preds

    eval_main(["--backbone", "test_vit", "--head", str(head), "--run", head.parent.name,
               "--out_dir", str(head.parent.parent), "--data_dir", str(contract), "--num_classes", "4",
               "--device", "cpu", "--num_workers", "0", "--splits", "id_val"])
    if random:
        df = pd.read_parquet(head.parent / "preds_id_val.parquet")
        L = np.eye(4, dtype=np.float32)[(df.pred.to_numpy() + 1) % 4]
        write_preds(head.parent, "id_val", df.idx, df.y, L)


def test_alpha0_agreement_with_the_lp_run_is_recorded(contract, tmp_path, capsys):
    head = _head(tmp_path)
    _lp_preds(contract, head)
    _wise(contract, tmp_path / "o", head, _theta1(tmp_path, head))
    meta = json.loads((tmp_path / "o" / "wise" / "a0.0" / "run.json").read_text())
    assert meta["lp_agreement_id_val"] == pytest.approx(1.0)
    assert meta["head_max_abs_bias"] == pytest.approx(float(torch.load(head)["bias"].abs().max()))
    assert "WARNING" not in capsys.readouterr().out


def test_alpha0_disagreement_with_the_lp_run_warns(contract, tmp_path, capsys):
    head = _head(tmp_path)
    _lp_preds(contract, head, random=True)
    _wise(contract, tmp_path / "o", head, _theta1(tmp_path, head))
    meta = json.loads((tmp_path / "o" / "wise" / "a0.0" / "run.json").read_text())
    assert meta["lp_agreement_id_val"] < 0.99
    assert "WARNING" in capsys.readouterr().out


def test_wise_alpha_grid_can_come_from_the_config(contract, tmp_path):
    head = _head(tmp_path)
    ck = _theta1(tmp_path, head)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("backbone: test_vit\nwise_alphas: [0, 0.2, 0.5]\n")
    out = tmp_path / "o"
    wise_main(["--backbone", "test_vit", "--lp_head", str(head), "--ft_ckpt", str(ck), "--run", "wise",
               "--out_dir", str(out), "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu",
               "--num_workers", "0", "--eval_splits", "test", "--config", str(cfg)])
    assert sorted(p.name for p in (out / "wise").iterdir()) == ["a0.0", "a0.2", "a0.5"]


def test_explicit_alphas_override_the_config(contract, tmp_path):
    head = _head(tmp_path)
    ck = _theta1(tmp_path, head)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("backbone: test_vit\nwise_alphas: [0, 0.2, 0.5]\n")
    out = tmp_path / "o"
    wise_main(["--backbone", "test_vit", "--lp_head", str(head), "--ft_ckpt", str(ck), "--run", "wise",
               "--out_dir", str(out), "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu",
               "--num_workers", "0", "--eval_splits", "test", "--config", str(cfg), "--alphas", "1"])
    assert sorted(p.name for p in (out / "wise").iterdir()) == ["a1.0"]


def test_deadline_stops_before_an_alpha_that_would_end_after_it(contract, tmp_path, monkeypatch, capsys):
    """Each alpha 'takes' 100 s on a fake clock; with 150 s left after the first, the second would overrun."""
    import time as _time

    from rft import wise as W

    clock = [1_000_000.0]
    monkeypatch.setattr(_time, "time", lambda: clock[0])
    real = W.predict

    def slow_predict(*a, **k):
        clock[0] += 100
        return real(*a, **k)
    monkeypatch.setattr(W, "predict", slow_predict)
    head = _head(tmp_path)
    ck = _theta1(tmp_path, head)
    out = tmp_path / "outputs"
    _wise(contract, out, head, ck, "--deadline", str(clock[0] + 250))
    assert (out / "wise" / "a0.0" / "run.json").exists() and (out / "wise" / "a0.5" / "run.json").exists()
    assert not (out / "wise" / "a1.0").exists()
    assert "deadline" in capsys.readouterr().out
    # the rerun (no deadline) skips the finished alphas and does the rest
    _wise(contract, out, head, ck)
    assert (out / "wise" / "a1.0" / "preds_test.parquet").exists()
