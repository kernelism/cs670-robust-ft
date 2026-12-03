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


def test_wise_cli_writes_preds_per_alpha_and_endpoints_match(contract, tmp_path):
    torch.manual_seed(0)
    w, b = torch.randn(4, 64), torch.randn(4)
    head = save_head(tmp_path / "h.pt", w, b, backbone="test_vit")
    m = build_classifier("test_vit", num_classes=4)
    sd = {k: v + 0.05 * torch.randn_like(v) for k, v in m.state_dict().items()}
    ck = tmp_path / "best.pt"
    torch.save(dict(model=sd, feat_norm=False, backbone="test_vit"), ck)
    out = tmp_path / "outputs"
    wise_main(["--backbone", "test_vit", "--lp_head", str(head), "--ft_ckpt", str(ck), "--run", "wise",
               "--out_dir", str(out), "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu",
               "--num_workers", "0", "--alphas", "0", "0.5", "1", "--eval_splits", "id_val", "test"])
    for a in ["a0.0", "a0.5", "a1.0"]:
        assert (out / "wise" / a / "preds_test.parquet").exists()
        assert json.loads((out / "wise" / a / "run.json").read_text())["method"] == "wise"
    # alpha=1 equals evaluating theta1 directly
    from rft.evaluate import main as eval_main
    eval_main(["--backbone", "test_vit", "--ckpt", str(ck), "--run", "theta1", "--out_dir", str(out),
               "--data_dir", str(contract), "--num_classes", "4", "--device", "cpu", "--num_workers", "0",
               "--splits", "test"])
    p1 = pd.read_parquet(out / "wise" / "a1.0" / "preds_test.parquet")
    q1 = pd.read_parquet(out / "theta1" / "preds_test.parquet")
    assert np.allclose(np.stack(p1.logits), np.stack(q1.logits), atol=1e-5)
