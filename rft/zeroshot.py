"""CLIP-style zero-shot head from an open_clip text tower, saved in the shared head format.

  python -m rft.zeroshot --backbone clip_vitl14 --out heads/clip_vitl14_zeroshot.pt

Same construction as Parthav's clip_fmow.zeroshot_head: for each class, encode every template, L2-normalise each,
average, L2-normalise again; weight = exp(logit_scale) * those class embeddings, bias 0. The head expects
L2-normalised projected image embeddings, so it is saved with feat_norm=True; with models.load_head the classifier
then computes exactly CLIP's logits, logit_scale * cos(image, class).

Text towers: clip_vitb16 / clip_vitl14 -> open_clip `ViT-*-quickgelu` pretrained='openai'. The image tower stays
timm's `*_clip_quickgelu_224.openai` model: same OpenAI weights and the same QuickGELU activation, so its output
equals open_clip's encode_image (checked 2026-12-15: B/16 rel err 0.0; the plain GELU timm model is off by 22%).
skyclip_vitl14 / remoteclip_vitl14 -> the checkpoint's own text tower.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .models import BACKBONES, backbone_spec, save_head


def load_clip_and_tokenizer(backbone: str, device="cpu"):
    """Full open_clip model (image + text) and tokenizer for a backbone with a text tower."""
    if not backbone_spec(backbone)["has_text_tower"]:
        raise ValueError(f"{backbone!r} has no text tower")
    spec = BACKBONES[backbone]
    import open_clip

    if spec.get("family", "timm") == "open_clip":
        from .backbones_ext import create_open_clip_model, open_clip_tokenizer

        model, _ = create_open_clip_model(spec, pretrained=True)
        tok = open_clip_tokenizer(spec)
    else:
        tt = spec["text_tower"]
        model = open_clip.create_model(tt["open_clip_name"], pretrained=tt["pretrained"])
        tok = open_clip.get_tokenizer(tt["open_clip_name"])
    return model.to(device).float().eval(), tok


@torch.no_grad()
def class_text_embeddings(model, tokenizer, classnames, templates, device="cpu") -> torch.Tensor:
    rows = []
    for c in classnames:
        e = model.encode_text(tokenizer([t.format(c) for t in templates]).to(device)).float()
        e = F.normalize(e, dim=-1).mean(0)
        rows.append(e / e.norm())
    return torch.stack(rows)


def build_zeroshot_head(backbone: str, classnames: list[str], templates: list[str], out_path, device="cpu",
                        model=None, tokenizer=None) -> Path:
    device = torch.device(device)
    if model is None:
        model, tokenizer = load_clip_and_tokenizer(backbone, device)
    W = class_text_embeddings(model, tokenizer, classnames, templates, device).cpu()
    scale = float(model.logit_scale.exp().item())
    return save_head(out_path, scale * W, torch.zeros(len(classnames)), backbone=backbone, feat_norm=True,
                     extra=dict(kind="zeroshot", logit_scale=scale, classnames=list(classnames),
                                templates=list(templates)))


def main(argv=None):
    from .fmow_prompts import CLASSNAMES, TEMPLATES
    from .utils import get_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    p = build_zeroshot_head(a.backbone, CLASSNAMES, TEMPLATES, a.out, get_device(a.device))
    print(f"zero-shot head ({len(CLASSNAMES)} classes x {len(TEMPLATES)} templates) -> {p}")


if __name__ == "__main__":
    main()
