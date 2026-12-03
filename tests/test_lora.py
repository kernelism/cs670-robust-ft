import torch

from rft.models import apply_lora, build_classifier, merged_state_dict


def _pair():
    torch.manual_seed(0)
    plain = build_classifier("test_vit", num_classes=4).eval()
    lora = build_classifier("test_vit", num_classes=4).eval()
    lora.load_state_dict(plain.state_dict())
    apply_lora(lora, rank=2)
    return plain, lora


def test_lora_starts_as_the_identity_update():
    plain, lora = _pair()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(plain(x), lora(x), atol=1e-6)


def test_only_lora_factors_and_head_are_trainable():
    _, lora = _pair()
    names = [n for n, p in lora.named_parameters() if p.requires_grad]
    assert names and all(("lora_" in n) or n.startswith("head.") for n in names)
    assert any(".attn.qkv.lora_A" in n for n in names) and any(".attn.proj.lora_B" in n for n in names)


def test_merged_state_dict_is_base_plus_scaled_BA_with_plain_keys():
    plain, lora = _pair()
    with torch.no_grad():
        for n, p in lora.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.1)
    sd = merged_state_dict(lora)
    assert set(sd) == set(plain.state_dict())
    mod = lora.backbone.blocks[0].attn.qkv
    expected = mod.base.weight + mod.scale * mod.lora_B @ mod.lora_A
    assert torch.allclose(sd["backbone.blocks.0.attn.qkv.weight"], expected)
    plain.load_state_dict(sd)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(plain(x), lora(x), atol=1e-5)


def test_merged_state_dict_without_lora_is_the_plain_state_dict():
    plain, _ = _pair()
    sd = merged_state_dict(plain)
    assert all(torch.equal(sd[k], v) for k, v in plain.state_dict().items())
