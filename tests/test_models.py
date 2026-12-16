import pytest
import timm
import torch

from rft.models import (
    BACKBONES,
    build_classifier,
    load_head,
    model_norm_stats,
    save_head,
)


def test_registry_names_the_two_project_backbones():
    assert BACKBONES["dinov2_vitb14"]["timm_name"] == "vit_base_patch14_dinov2.lvd142m"
    # OpenAI CLIP weights need QuickGELU; the open_clip text tower (zero-shot head) is ViT-B-16-quickgelu
    assert BACKBONES["clip_vitb16"]["timm_name"] == "vit_base_patch16_clip_quickgelu_224.openai"
    assert BACKBONES["clip_vitb16"]["text_tower"]["open_clip_name"] == "ViT-B-16-quickgelu"
    assert BACKBONES["clip_vitl14"]["timm_name"] == "vit_large_patch14_clip_quickgelu_224.openai"


def test_classifier_is_backbone_plus_linear_head_on_pooled_feature():
    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    f = m.features(x)
    assert f.shape == (2, m.feat_dim)
    assert torch.allclose(m(x), m.head(f), atol=1e-6)
    assert m(x).shape == (2, 4)


def test_dinov2_at_224_uses_a_16x16_patch14_grid():
    m = build_classifier("dinov2_vitb14", num_classes=62, pretrained=False)
    pe = m.backbone.patch_embed
    assert pe.patch_size == (14, 14)
    assert pe.grid_size == (16, 16)
    assert m.backbone.pos_embed.shape[1] == 16 * 16 + 1
    assert m.feat_dim == 768
    with torch.no_grad():
        assert m.eval()(torch.randn(1, 3, 224, 224)).shape == (1, 62)


def test_dinov2_518_pos_embed_resamples_into_the_224_model():
    from timm.models.vision_transformer import checkpoint_filter_fn

    src = timm.create_model("vit_base_patch14_dinov2", pretrained=False, num_classes=0)  # native 518
    assert src.pos_embed.shape[1] == 37 * 37 + 1
    m = build_classifier("dinov2_vitb14", num_classes=62, pretrained=False)
    sd = checkpoint_filter_fn(src.state_dict(), m.backbone)
    m.backbone.load_state_dict(sd, strict=True)
    assert torch.equal(m.backbone.pos_embed[:, 0], src.pos_embed[:, 0])  # cls pos untouched


def test_clip_feature_is_the_512d_projected_image_embedding():
    m = build_classifier("clip_vitb16", num_classes=62, pretrained=False)
    assert m.feat_dim == 512
    assert m.backbone.patch_embed.grid_size == (14, 14)


def test_norm_stats_come_from_timm_config():
    mean, std = model_norm_stats("dinov2_vitb14")
    assert mean == pytest.approx((0.485, 0.456, 0.406))
    mean, std = model_norm_stats("clip_vitb16")
    assert mean == pytest.approx((0.48145466, 0.4578275, 0.40821073))


def test_head_roundtrip_and_external_head(tmp_path):
    torch.manual_seed(0)
    m = build_classifier("test_vit", num_classes=4, pretrained=False)
    w, b = torch.randn(4, m.feat_dim), torch.randn(4)
    p = save_head(tmp_path / "head.pt", w, b, backbone="test_vit")
    load_head(m, p)
    assert torch.equal(m.head.weight.data, w) and torch.equal(m.head.bias.data, b)


def test_load_head_rejects_wrong_backbone(tmp_path):
    m = build_classifier("test_vit", num_classes=4, pretrained=False)
    p = save_head(tmp_path / "h.pt", torch.zeros(4, m.feat_dim), torch.zeros(4), backbone="clip_vitb16")
    with pytest.raises(ValueError):
        load_head(m, p)


def test_feat_norm_head_l2_normalises_features(tmp_path):
    m = build_classifier("test_vit", num_classes=4, pretrained=False).eval()
    p = save_head(tmp_path / "h.pt", torch.randn(4, m.feat_dim), torch.zeros(4), backbone="test_vit", feat_norm=True)
    load_head(m, p)
    x = torch.randn(3, 3, 224, 224)
    assert torch.allclose(m.features(x).norm(dim=-1), torch.ones(3), atol=1e-5)


def test_grad_checkpointing_gives_same_gradients():
    x = torch.randn(2, 3, 224, 224)
    grads = []
    for ckpt in (False, True):
        torch.manual_seed(0)
        m = build_classifier("test_vit", num_classes=4, pretrained=False, grad_checkpointing=ckpt).train()
        m(x).sum().backward()
        grads.append(m.backbone.patch_embed.proj.weight.grad.clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


def test_test_vit_pretrained_init_is_fixed_regardless_of_global_seed():
    torch.manual_seed(1)
    a = build_classifier("test_vit", num_classes=4)
    torch.manual_seed(2)
    b = build_classifier("test_vit", num_classes=4)
    assert torch.equal(a.backbone.patch_embed.proj.weight, b.backbone.patch_embed.proj.weight)


def test_head_hash_depends_on_content_not_path(tmp_path):
    from rft.models import head_hash

    w, b = torch.randn(4, 64), torch.randn(4)
    p1 = save_head(tmp_path / "a.pt", w, b, backbone="test_vit")
    p2 = save_head(tmp_path / "sub" / "b.pt", w, b, backbone="test_vit")
    p3 = save_head(tmp_path / "c.pt", w + 1, b, backbone="test_vit")
    assert head_hash(p1) == head_hash(p2) != head_hash(p3)
    assert len(head_hash(p1)) == 16


def test_weight_files_of_a_fixed_init_backbone_is_empty_and_never_downloads():
    from rft.models import weight_files, weight_sha256

    assert weight_files("test_vit") == {} and weight_files("test_open_clip") == {} and weight_sha256("test_satlas") == {}


def test_weight_files_of_open_clip_backbones_name_their_own_checkpoint(tmp_path, monkeypatch):
    """No download: RemoteCLIP resolves to its pinned HF file (None when not cached), SkyCLIP to the slim dict."""
    import huggingface_hub

    import rft.backbones_ext as ext
    from rft.models import weight_files

    calls = []

    def fake_cache(repo, fn, revision=None):
        calls.append((repo, fn, revision))
        return str(tmp_path / fn)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake_cache)
    label = f"{ext.REMOTECLIP_REPO}@{ext.REMOTECLIP_REVISION}/{ext.REMOTECLIP_FILE}"
    assert weight_files("remoteclip_vitl14") == {label: str(tmp_path / ext.REMOTECLIP_FILE)}
    assert calls == [(ext.REMOTECLIP_REPO, ext.REMOTECLIP_FILE, ext.REMOTECLIP_REVISION)]
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: object())  # "not cached"
    assert weight_files("remoteclip_vitl14") == {label: None}
    monkeypatch.setenv("RFT_CACHE_DIR", str(tmp_path / "cache"))
    assert weight_files("skyclip_vitl14") == {"skyclip slim state dict": None}
