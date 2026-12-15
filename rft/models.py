"""Backbone registry (timm) and the classifier = backbone + linear head on the pooled feature.

The pooled feature is the same tensor the linear probe is trained on:
  * dinov2_vitb14: CLS token after the final LayerNorm (768-d), timm global_pool='token'.
  * clip_vitb16:   CLIP's projected image embedding (512-d) = timm's openai `head`
                   (= visual.proj, zero bias). This matches open_clip/clip `encode_image`,
                   so a zero-shot text head (62x512 class embeddings, times the logit scale)
                   can be loaded with `save_head(..., feat_norm=True)` + `load_head`.
"""
from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = {
    "dinov2_vitb14": dict(
        timm_name="vit_base_patch14_dinov2.lvd142m",
        # weights are 518px (37x37 grid); timm resamples pos_embed to the 16x16 grid at load
        kwargs=dict(img_size=224, num_classes=0),
    ),
    "clip_vitb16": dict(
        timm_name="vit_base_patch16_clip_224.openai",
        kwargs=dict(),  # keep the 768->512 projection head (no classifier)
    ),
    # tiny ViT for tests; never downloads. Its "pretrained" weights are a fixed-seed init, so
    # every stage (LP, FT, WiSE theta0) sees the same starting backbone.
    "test_vit": dict(timm_name="test_vit", kwargs=dict(img_size=224, num_classes=0), fixed_init_seed=1234),
}


def create_backbone(name: str, pretrained: bool = True) -> nn.Module:
    spec = BACKBONES[name]
    if "fixed_init_seed" in spec:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec["fixed_init_seed"])
            return timm.create_model(spec["timm_name"], pretrained=False, **spec["kwargs"])
    return timm.create_model(spec["timm_name"], pretrained=pretrained, **spec["kwargs"])


def model_norm_stats(name: str):
    """Per-backbone mean/std from timm's pretrained data config (no download needed)."""
    m = timm.create_model(BACKBONES[name]["timm_name"], pretrained=False, **BACKBONES[name]["kwargs"])
    cfg = timm.data.resolve_data_config({}, model=m)
    return tuple(cfg["mean"]), tuple(cfg["std"])


# TASK-2 STUB, REPLACED BY TASK 1's backbone_spec AT MERGE (keep Task 1's version, delete this one).
def backbone_spec(name: str) -> dict:
    mean, std = model_norm_stats(name)
    return dict(input_size=224, mean=mean, std=std, family="timm", has_text_tower=False)


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int, backbone_name: str, feat_norm: bool = False):
        super().__init__()
        self.backbone = backbone
        self.backbone_name = backbone_name
        with torch.no_grad():
            self.feat_dim = int(_feature_dim(backbone))
        self.head = nn.Linear(self.feat_dim, num_classes)
        self.feat_norm = feat_norm

    def features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        return F.normalize(f, dim=-1) if self.feat_norm else f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def _feature_dim(backbone: nn.Module) -> int:
    head = getattr(backbone, "head", None)
    if isinstance(head, nn.Linear):
        return head.out_features
    return backbone.num_features


def build_classifier(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    grad_checkpointing: bool = False,
    feat_norm: bool = False,
) -> Classifier:
    bb = create_backbone(name, pretrained=pretrained)
    if grad_checkpointing:
        bb.set_grad_checkpointing(True)
    return Classifier(bb, num_classes, name, feat_norm=feat_norm)


def save_head(path, weight, bias, backbone: str, feat_norm: bool = False, extra: dict | None = None) -> Path:
    """Head file format shared by LP, LP-FT init, WiSE theta0 and external (e.g. CLIP zero-shot) heads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = dict(
        weight=torch.as_tensor(weight, dtype=torch.float32).clone(),
        bias=torch.as_tensor(bias, dtype=torch.float32).clone(),
        backbone=backbone,
        feat_norm=bool(feat_norm),
        extra=extra or {},
    )
    torch.save(obj, path)
    return path


def head_hash(path) -> str:
    """Content hash of a head file (weight, bias, feat_norm), independent of its path."""
    import hashlib
    obj = torch.load(path, map_location="cpu", weights_only=False)
    h = hashlib.sha256()
    for t in (obj["weight"], obj["bias"]):
        h.update(t.detach().to(torch.float32).contiguous().numpy().tobytes())
    h.update(str(bool(obj.get("feat_norm", False))).encode())
    return h.hexdigest()[:16]


def load_head(model: Classifier, path) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj["backbone"] != model.backbone_name:
        raise ValueError(f"head was fit on {obj['backbone']!r}, model is {model.backbone_name!r}")
    w, b = obj["weight"], obj["bias"]
    if tuple(w.shape) != tuple(model.head.weight.shape):
        raise ValueError(f"head shape {tuple(w.shape)} != model head {tuple(model.head.weight.shape)}")
    with torch.no_grad():
        model.head.weight.copy_(w)
        model.head.bias.copy_(b)
    model.feat_norm = bool(obj.get("feat_norm", False))
    return obj


# ---------------------------------------------------------------------------------------------
# LoRA fallback (only if full FT cannot fit; then use it for every method of that backbone).
# ---------------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = base(x) + scale * x A^T B^T, base frozen; B starts at zero so the update starts at 0."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = float(alpha if alpha is not None else rank) / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)

    def merged_weight(self):
        return self.base.weight + self.scale * self.lora_B @ self.lora_A


LORA_TARGETS = ("attn.qkv", "attn.proj")


def apply_lora(model: Classifier, rank: int, alpha: float | None = None) -> Classifier:
    """Freeze the backbone and add LoRA factors to every attention qkv/proj linear. Head stays trainable."""
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    targets = [n for n, m in model.backbone.named_modules()
               if isinstance(m, nn.Linear) and n.endswith(LORA_TARGETS)]
    for name in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.backbone.get_submodule(parent_name)
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha))
    model.lora_rank = rank
    return model


def merged_state_dict(model: Classifier) -> dict:
    """Plain-Classifier state dict (LoRA folded in: W0 + scale*B@A). WiSE on a LoRA run then
    interpolates merged weights, i.e. theta0 + alpha * dW for the adapted linears."""
    sd = {}
    lora_mods = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    for k, v in model.state_dict().items():
        owner = next((n for n in lora_mods if k.startswith(n + ".")), None)
        if owner is None:
            sd[k] = v.detach().clone()
            continue
        leaf = k[len(owner) + 1:]
        if leaf == "base.weight":
            sd[f"{owner}.weight"] = lora_mods[owner].merged_weight().detach().clone()
        elif leaf == "base.bias":
            sd[f"{owner}.bias"] = v.detach().clone()
        # lora_A / lora_B are folded into the weight
    return sd
