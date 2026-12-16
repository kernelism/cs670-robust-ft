"""Backbone registry (timm) and the classifier = backbone + linear head on the pooled feature.

The pooled feature is the same tensor the linear probe is trained on:
  * dinov2_vitb14: CLS token after the final LayerNorm (768-d), timm global_pool='token'.
  * clip_vitb16:   CLIP's projected image embedding (512-d) = timm's openai QuickGELU `head`
                   (= visual.proj, zero bias). This matches open_clip/clip `encode_image`,
                   so a zero-shot text head (62x512 class embeddings, times the logit scale)
                   can be loaded with `save_head(..., feat_norm=True)` + `load_head`.

Satellite round (2026-12-15 spec), every feature the pooled embedding the model was pretrained to produce:
  * dinov3_vitl16_web / _sat: mean of the 196 patch tokens after the final norm, CLS + 4 registers excluded
                   (1024-d), timm Eva at 224 (RoPE, 14x14 grid); chosen on id_val (see _DINOV3_TIMM).
  * clip_vitl14:   projected image embedding (768-d), timm openai QuickGELU image tower; text from open_clip.
  * skyclip_vitl14: projected image embedding (768-d), open_clip ViT-L-14-quickgelu + SkyScript checkpoint.
  * remoteclip_vitl14: projected image embedding (768-d), open_clip ViT-L-14-quickgelu + RemoteCLIP checkpoint.
  * satlas_swinv2b: global average pool of the last Swin-v2-B stage after the final norm (1024-d), input 256.
  * prithvi_eo2_300m: mean of encoder tokens (CLS excluded) after the final norm (1024-d), RGB into B/G/R bands.
Non-timm wrappers live in rft.backbones_ext. `backbone_spec(name)` gives input size, norm stats and family.
"""
from __future__ import annotations

import functools
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
# DINOv3 readout: mean of the patch tokens after the final norm, CLS + 4 registers excluded (timm Eva global_pool='avg'
# pools x[:, num_prefix_tokens:]; use_fc_norm=False keeps the pretrained final norm on every token before pooling).
# Chosen on id_val only (LP on L2-normalised features, 3k train / 1k id_val): sat CLS 31.2 -> patch mean 37.3,
# web 42.9 -> 41.8 (within noise); applied to both DINOv3 models alike.
_DINOV3_TIMM = dict(img_size=224, num_classes=0, global_pool="avg", use_fc_norm=False)

BACKBONES = {
    "dinov2_vitb14": dict(
        timm_name="vit_base_patch14_dinov2.lvd142m",
        # weights are 518px (37x37 grid); timm resamples pos_embed to the 16x16 grid at load
        kwargs=dict(img_size=224, num_classes=0),
    ),
    "clip_vitb16": dict(
        # QuickGELU, as the OpenAI weights were trained (plain vit_base_patch16_clip_224.openai builds nn.GELU and
        # drifts from open_clip's encode_image, so the open_clip zero-shot head would not match it)
        timm_name="vit_base_patch16_clip_quickgelu_224.openai",
        kwargs=dict(),  # keep the 768->512 projection head (no classifier)
        text_tower=dict(open_clip_name="ViT-B-16-quickgelu", pretrained="openai"),
    ),
    # tiny ViT for tests; never downloads. Its "pretrained" weights are a fixed-seed init, so
    # every stage (LP, FT, WiSE theta0) sees the same starting backbone.
    "test_vit": dict(timm_name="test_vit", kwargs=dict(img_size=224, num_classes=0), fixed_init_seed=1234),
    # ---- satellite round ------------------------------------------------------------------------------------
    "dinov3_vitl16_web": dict(timm_name="vit_large_patch16_dinov3.lvd1689m", kwargs=dict(_DINOV3_TIMM)),
    "dinov3_vitl16_sat": dict(
        timm_name="vit_large_patch16_dinov3.sat493m",
        kwargs=dict(_DINOV3_TIMM),
        expect_norm=((0.430, 0.411, 0.296), (0.213, 0.156, 0.143)),  # DINOv3 paper's SAT-493M stats
    ),
    "clip_vitl14": dict(
        # OpenAI weights were trained with QuickGELU: the _quickgelu_ timm model reproduces open_clip's encode_image
        # exactly; plain vit_large_patch14_clip_224.openai builds nn.GELU (cos ~0.89 to the true embedding)
        timm_name="vit_large_patch14_clip_quickgelu_224.openai",
        kwargs=dict(),  # keep the 1024->768 projection head, as clip_vitb16
        text_tower=dict(open_clip_name="ViT-L-14-quickgelu", pretrained="openai"),
    ),
    # OpenAI weights (and SkyCLIP, trained on from them with open_clip's OpenAI loader) use QuickGELU
    "skyclip_vitl14": dict(family="open_clip", open_clip_name="ViT-L-14-quickgelu", weights="skyclip",
                           mean=_CLIP_MEAN, std=_CLIP_STD),
    # RemoteCLIP: also continued from OpenAI weights via open_clip's openai loader (QuickGELU); see backbones_ext
    "remoteclip_vitl14": dict(family="open_clip", open_clip_name="ViT-L-14-quickgelu", weights="remoteclip",
                              mean=_CLIP_MEAN, std=_CLIP_STD),
    "satlas_swinv2b": dict(family="satlas", input_size=256, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    "prithvi_eo2_300m": dict(family="prithvi", config_name="PRITHVI_300M_CFG"),
    # tiny fixed-seed stand-ins for the non-timm families (tests; never download)
    "test_open_clip": dict(family="open_clip", tiny=True, fixed_init_seed=1235, mean=_CLIP_MEAN, std=_CLIP_STD),
    "test_satlas": dict(family="satlas", tiny=True, fixed_init_seed=1236, input_size=256,
                        mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    "test_prithvi": dict(family="prithvi", tiny=True, fixed_init_seed=1237, config_name="TINY_PRITHVI_CFG"),
}


def _family(name: str) -> str:
    return BACKBONES[name].get("family", "timm")


def _prithvi_cfg(name: str) -> dict:
    from . import backbones_ext

    return getattr(backbones_ext, BACKBONES[name]["config_name"])


@functools.lru_cache(maxsize=None)
def _backbone_spec(name: str) -> tuple:
    spec = BACKBONES[name]
    fam = _family(name)
    if fam == "timm":
        # timm's pretrained cfg (no model build, no download); identical to resolve_data_config on the model
        cfg = timm.models.get_pretrained_cfg(spec["timm_name"])
        mean, std = tuple(cfg.mean), tuple(cfg.std)
        if "expect_norm" in spec:
            em, es = spec["expect_norm"]
            close = all(abs(a - b) < 1e-6 for a, b in zip(mean + std, tuple(em) + tuple(es)))
            if not close:
                raise ValueError(f"{name}: timm norm stats {mean}/{std} != expected {em}/{es}")
        size = int(spec["kwargs"].get("img_size", cfg.input_size[-1]))
    elif fam == "prithvi":
        from .backbones_ext import prithvi_rgb_norm_stats

        cfg = _prithvi_cfg(name)
        mean, std = prithvi_rgb_norm_stats(cfg)
        size = int(cfg["img_size"])
    else:
        mean, std = tuple(spec["mean"]), tuple(spec["std"])
        size = int(spec.get("input_size", 224))
    has_text = fam == "open_clip" or "text_tower" in spec
    return size, tuple(float(m) for m in mean), tuple(float(s) for s in std), fam, has_text


def backbone_spec(name: str) -> dict:
    """{'input_size': int, 'mean': (r, g, b), 'std': (r, g, b), 'family': 'timm'|'open_clip'|'satlas'|'prithvi',
    'has_text_tower': bool}. `mean`/`std` are what Normalize applies after ToTensor at `input_size`."""
    size, mean, std, fam, has_text = _backbone_spec(name)
    return dict(input_size=size, mean=mean, std=std, family=fam, has_text_tower=has_text)


def create_backbone(name: str, pretrained: bool = True) -> nn.Module:
    spec = BACKBONES[name]
    fam = _family(name)
    if fam != "timm":
        from . import backbones_ext as ext

        if fam == "prithvi":
            spec = dict(spec, config=_prithvi_cfg(name))
        make = dict(open_clip=ext.create_open_clip_backbone, satlas=ext.create_satlas_backbone,
                    prithvi=ext.create_prithvi_backbone)[fam]
        return make(spec, pretrained=pretrained)
    if "fixed_init_seed" in spec:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec["fixed_init_seed"])
            return timm.create_model(spec["timm_name"], pretrained=False, **spec["kwargs"])
    m = timm.create_model(spec["timm_name"], pretrained=pretrained, **spec["kwargs"])
    m.load_report = dict(missing=[], unexpected=[], source="random init")
    if pretrained:
        # timm loads strictly (any missing/unexpected key raises) unless num_classes differs from the checkpoint's,
        # in which case it drops the classifier and loads non-strictly. Every registry entry keeps it strict.
        if m.num_classes != m.pretrained_cfg.get("num_classes"):
            raise ValueError(f"{name}: num_classes {m.num_classes} != checkpoint's "
                             f"{m.pretrained_cfg.get('num_classes')}; timm would load non-strictly")
        m.load_report["source"] = f"timm {spec['timm_name']} (strict load)"
    return m


def weight_files(name: str) -> dict:
    """{label: local path} of the cached files the pretrained weights of `name` were loaded from (call after
    create_backbone(name, pretrained=True), which downloads them). Nothing is downloaded here; a file that is not
    in the cache maps to None. clip_* text towers (rft.zeroshot) load from the same HF repo as the image tower."""
    from huggingface_hub import try_to_load_from_cache

    from . import backbones_ext as ext

    spec, fam = BACKBONES[name], _family(name)
    if spec.get("tiny") or "fixed_init_seed" in spec:
        return {}
    if fam == "timm":
        repo = timm.models.get_pretrained_cfg(spec["timm_name"]).hf_hub_id
        found = {}
        for fn in ("model.safetensors", "pytorch_model.bin", "open_clip_model.safetensors",
                   "open_clip_pytorch_model.bin"):   # timm's file; for CLIP also open_clip's (text tower)
            p = try_to_load_from_cache(repo, fn)
            if isinstance(p, str):
                found[f"{repo}/{fn}"] = p
        return found or {repo: None}
    if fam == "satlas":
        p = ext.cache_dir() / "satlas" / Path(ext.SATLAS_URL).name
        return {ext.SATLAS_URL: str(p) if p.exists() else None}
    if fam == "prithvi":
        p = try_to_load_from_cache(ext.PRITHVI_REPO, ext.PRITHVI_FILE, revision=ext.PRITHVI_REVISION)
        return {f"{ext.PRITHVI_REPO}@{ext.PRITHVI_REVISION}/{ext.PRITHVI_FILE}": p if isinstance(p, str) else None}
    if spec["weights"] == "remoteclip":
        p = try_to_load_from_cache(ext.REMOTECLIP_REPO, ext.REMOTECLIP_FILE, revision=ext.REMOTECLIP_REVISION)
        return {f"{ext.REMOTECLIP_REPO}@{ext.REMOTECLIP_REVISION}/{ext.REMOTECLIP_FILE}":
                p if isinstance(p, str) else None}
    p = ext.cache_dir() / "skyclip_vitl14" / "skyclip_vitl14_state_dict.pt"
    return {"skyclip slim state dict": str(p) if p.exists() else None}


def weight_sha256(name: str) -> dict:
    """{label: {'path', 'sha256'}} for weight_files(name); SkyCLIP also reports the deleted zip's sha256."""
    from .backbones_ext import sha256_file

    out = {}
    for label, path in weight_files(name).items():
        out[label] = dict(path=path, sha256=sha256_file(path) if path else None)
        if path and label == "skyclip slim state dict":
            out[label]["zip_sha256"] = torch.load(path, map_location="cpu", weights_only=False, mmap=True).get(
                "zip_sha256")
    return out


def model_norm_stats(name: str):
    """Per-backbone (mean, std), read from backbone_spec (timm's pretrained data config for timm backbones)."""
    s = backbone_spec(name)
    return s["mean"], s["std"]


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
