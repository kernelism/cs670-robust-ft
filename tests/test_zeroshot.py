"""Zero-shot head from an open_clip text tower (tiny fixed-seed CLIP, no downloads) + FMoW prompts."""
import json

import pytest
import torch
import torch.nn.functional as F

from rft.models import build_classifier, load_head


def test_fmow_prompts_match_wilds_categories_and_parthav_templates():
    from rft.fmow_prompts import CLASSNAMES, FMOW_CATEGORIES, TEMPLATES

    assert len(FMOW_CATEGORIES) == 62 == len(set(FMOW_CATEGORIES))
    assert list(FMOW_CATEGORIES) == sorted(FMOW_CATEGORIES)  # WILDS order = label index order
    assert FMOW_CATEGORIES[0] == "airport" and FMOW_CATEGORIES[-1] == "zoo"
    assert CLASSNAMES == [c.replace("_", " ") for c in FMOW_CATEGORIES]
    assert "single-unit residential" in CLASSNAMES and "place of worship" in CLASSNAMES
    assert TEMPLATES == [
        "a satellite photo of {}.",
        "a satellite image of {}.",
        "an aerial view of {}.",
        "a centered satellite photo of {}.",
        "a overhead satellite image showing {}.",
    ]


def _reference_head(clip, tok, classnames, templates):
    """Parthav's clip_fmow.zeroshot_head: per-template L2 norm, mean, L2 norm, times exp(logit_scale)."""
    rows = []
    with torch.no_grad():
        for c in classnames:
            e = clip.encode_text(tok([t.format(c) for t in templates])).float()
            e = F.normalize(e, dim=-1).mean(0)
            rows.append(e / e.norm())
    return clip.logit_scale.exp().item() * torch.stack(rows)


def test_build_zeroshot_head_is_normalised_logit_scaled_and_feat_norm(tmp_path):
    from rft.backbones_ext import create_open_clip_model
    from rft.models import BACKBONES
    from rft.zeroshot import build_zeroshot_head, load_clip_and_tokenizer

    classnames = ["airport", "barn", "dam"]
    templates = ["a satellite photo of {}.", "an aerial view of {}."]
    p = build_zeroshot_head("test_open_clip", classnames, templates, tmp_path / "zs.pt", device="cpu")
    obj = torch.load(p, weights_only=False)
    assert obj["feat_norm"] is True and obj["backbone"] == "test_open_clip"
    assert obj["weight"].shape == (3, 32) and torch.count_nonzero(obj["bias"]) == 0
    scale = obj["extra"]["logit_scale"]
    assert scale == pytest.approx(100.0, rel=1e-4)  # tiny cfg: init_logit_scale=log(100), like trained CLIP
    assert torch.allclose(obj["weight"].norm(dim=-1), torch.full((3,), scale), rtol=1e-5)
    assert obj["extra"]["classnames"] == classnames and obj["extra"]["templates"] == templates

    clip, tok = load_clip_and_tokenizer("test_open_clip", device="cpu")
    ref = _reference_head(clip, tok, classnames, templates)
    assert torch.allclose(obj["weight"], ref, atol=1e-5)


def test_zeroshot_head_on_the_backbone_reproduces_clip_logits(tmp_path):
    from rft.zeroshot import build_zeroshot_head, load_clip_and_tokenizer

    classnames, templates = ["airport", "barn", "dam", "zoo"], ["a satellite photo of {}."]
    p = build_zeroshot_head("test_open_clip", classnames, templates, tmp_path / "zs.pt", device="cpu")
    m = build_classifier("test_open_clip", num_classes=4).eval()
    load_head(m, p)
    assert m.feat_norm is True
    clip, tok = load_clip_and_tokenizer("test_open_clip", device="cpu")
    x = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        img = F.normalize(clip.encode_image(x), dim=-1)
        txt = F.normalize(clip.encode_text(tok([templates[0].format(c) for c in classnames])), dim=-1)
        ref = clip.logit_scale.exp() * img @ txt.T
        assert torch.allclose(m(x), ref, atol=1e-4)


def test_zeroshot_rejects_backbone_without_text_tower(tmp_path):
    from rft.zeroshot import build_zeroshot_head

    with pytest.raises(ValueError):
        build_zeroshot_head("dinov3_vitl16_sat", ["a"], ["{}"], tmp_path / "x.pt", device="cpu")


def test_zeroshot_cli_writes_head(tmp_path):
    from rft.zeroshot import main

    out = tmp_path / "h.pt"
    main(["--backbone", "test_open_clip", "--out", str(out), "--device", "cpu"])
    obj = torch.load(out, weights_only=False)
    assert obj["weight"].shape == (62, 32) and obj["feat_norm"] is True
    assert json.dumps(obj["extra"]["templates"])  # serialisable record of the prompts
