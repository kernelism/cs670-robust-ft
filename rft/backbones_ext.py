"""Non-timm backbones (satellite round), wrapped to the same interface as the timm ones:

    forward(x) -> pooled feature (B, D);  .num_features == D;  .set_grad_checkpointing(bool);
    .load_report = {'missing': [...], 'unexpected': [...], ...} after a pretrained load (empty lists or it raised).

Families (see models.BACKBONES):
  * open_clip  SkyCLIP ViT-L/14: OpenCLIP `ViT-L-14-quickgelu` + the SkyScript checkpoint.
               RemoteCLIP ViT-L/14: OpenCLIP `ViT-L-14-quickgelu` + chendelong/RemoteCLIP `RemoteCLIP-ViT-L-14.pt`.
               Feature = the projected image embedding (`encode_image`, 768-d, not normalised). Only the image tower
               is the backbone; the text tower is loaded separately by rft.zeroshot. The spec's `weights` names the
               checkpoint (OPEN_CLIP_WEIGHTS).
  * satlas     SatlasPretrain Swin-v2-B, NAIP RGB single-image (torchgeo `Swin_V2_B_Weights.NAIP_RGB_SI_SATLAS`, same
               checkpoint URL + hash, built here with torchvision so torchgeo is not needed at run time). Feature =
               global average pool of the last stage after the final norm (1024-d); classifier head dropped.
  * prithvi    Prithvi-EO-2.0-300M (HLS, 6 bands, 30 m), encoder only, T=1. Feature = mean of the encoder's output
               tokens after the final norm, CLS excluded (1024-d). See PrithviRGB for the RGB -> 6-band mapping.

Tiny fixed-seed variants (`test_open_clip`, `test_satlas`, `test_prithvi`) exercise every code path without downloads.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


# ============================================================================================ cache / download
def cache_dir() -> Path:
    """$RFT_CACHE_DIR, else $TORCH_HOME/rft, else ~/.cache/rft."""
    if os.environ.get("RFT_CACHE_DIR"):
        return Path(os.environ["RFT_CACHE_DIR"])
    if os.environ.get("TORCH_HOME"):
        return Path(os.environ["TORCH_HOME"]) / "rft"
    return Path.home() / ".cache" / "rft"


def download(url: str, dest: Path, expected_size: int | None = None, chunk: int = 1 << 22) -> Path:
    """Resumable HTTP download: bytes go to <dest>.part (resumed with a Range request), renamed when complete."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if expected_size and have == expected_size:  # finished earlier, rename was interrupted
        part.replace(dest)
        return dest
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r:
        if have and r.status != 206:  # server ignored the Range: start over
            have = 0
        length = r.headers.get("Content-Length")
        total = have + int(length) if length is not None else None   # unknown when the server omits it
        size_s = f"{total / 1e9:.2f} GB" if total is not None else "size unknown"
        print(f"download {url} -> {dest} ({size_s}, resuming at {have / 1e9:.2f} GB)", flush=True)
        with open(part, "ab" if have else "wb") as f:
            while True:
                b = r.read(chunk)
                if not b:
                    break
                f.write(b)
    size = part.stat().st_size
    if (expected_size and size != expected_size) or (total is not None and size != total):
        raise IOError(f"incomplete download of {url}: {size} bytes, expected {expected_size or total}")
    part.replace(dest)
    return dest


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_exact(module: nn.Module, state_dict: dict, what: str, allow_missing=()) -> dict:
    """load_state_dict(strict=False), then fail loudly on any missing/unexpected key not explicitly allowed."""
    res = module.load_state_dict(state_dict, strict=False)
    missing = [k for k in res.missing_keys if k not in allow_missing]
    report = dict(missing=list(res.missing_keys), unexpected=list(res.unexpected_keys), n_loaded=len(state_dict))
    if missing or res.unexpected_keys:
        raise RuntimeError(f"{what}: missing={missing[:20]} unexpected={res.unexpected_keys[:20]}")
    return report


def _fixed_init(seed: int, fn):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return fn()


# ============================================================================================ open_clip
SKYCLIP_URL = ("https://opendatasharing.s3.us-west-2.amazonaws.com/SkyScript/ckpt/"
               "SkyCLIP_ViT_L14_top30pct_filtered_by_CLIP_laion_RS.zip")
SKYCLIP_ZIP_SIZE = 4486300088

# Tiny CLIP for tests: same class + code path as ViT-L-14-quickgelu, logit scale like a trained CLIP (100).
TINY_CLIP_CFG = dict(
    embed_dim=32,
    quick_gelu=True,
    vision_cfg=dict(image_size=224, layers=2, width=64, patch_size=32, head_width=32),
    text_cfg=dict(context_length=77, vocab_size=49408, width=32, heads=2, layers=1),
)


def clean_open_clip_state_dict(obj) -> dict:
    """OpenCLIP training checkpoint {'epoch', 'state_dict' (DDP 'module.' prefix), 'optimizer', ...} -> model sd."""
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}


@contextlib.contextmanager
def file_lock(path: Path):
    """Exclusive fcntl lock on `path` (created if missing): one process at a time downloads / extracts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def skyclip_state_dict_path() -> Path:
    """Download the SkyCLIP zip (resumable), extract its checkpoint and keep a slim model-only state dict.
    Once the slim file is written and loads back with the same keys and shapes, the 4.5 GB zip and the extracted
    training checkpoint are deleted (the zip's sha256 is kept in the slim file as `zip_sha256`). On Kaggle,
    RFT_CACHE_DIR points outside /kaggle/working so none of this lands in the saved output. A file lock makes a
    second process (the other GPU) wait for the first one's slim file instead of racing it."""
    d = cache_dir() / "skyclip_vitl14"
    slim = d / "skyclip_vitl14_state_dict.pt"
    if slim.exists():
        return slim
    with file_lock(cache_dir() / "skyclip_vitl14.lock"):   # outside d, so d holds only the slim file at the end
        if slim.exists():   # another process finished while we waited
            return slim
        return _skyclip_extract(d, slim)


def _skyclip_extract(d: Path, slim: Path) -> Path:
    z = download(SKYCLIP_URL, d / Path(SKYCLIP_URL).name, expected_size=SKYCLIP_ZIP_SIZE)
    with zipfile.ZipFile(z) as zf:
        members = [m for m in zf.namelist() if m.endswith((".pt", ".pth", ".bin")) and not m.startswith("__MACOSX")]
        if len(members) != 1:
            raise RuntimeError(f"expected one checkpoint in {z}, found {members}")
        tmp = d / "extracted.pt"
        with zf.open(members[0]) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 24)
    obj = torch.load(tmp, map_location="cpu", weights_only=False, mmap=True)
    sd = {k: v.clone() for k, v in clean_open_clip_state_dict(obj).items()}
    info = {k: obj[k] for k in ("epoch", "name") if isinstance(obj, dict) and k in obj}
    zip_sha = sha256_file(z)
    torch.save(dict(state_dict=sd, source=SKYCLIP_URL, member=members[0], info=info, zip_sha256=zip_sha),
               slim.with_suffix(".tmp"))
    del obj
    back = torch.load(slim.with_suffix(".tmp"), map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    if set(back) != set(sd) or any(back[k].shape != sd[k].shape for k in sd):
        raise RuntimeError(f"slim SkyCLIP state dict {slim.with_suffix('.tmp')} does not match the checkpoint")
    del back
    slim.with_suffix(".tmp").replace(slim)
    tmp.unlink()
    z.unlink()   # 4.5 GB; the slim file is all that is loaded from now on
    print(f"SkyCLIP: slim state dict {slim} ({slim.stat().st_size / 1e9:.2f} GB); zip (sha256 {zip_sha}) deleted",
          flush=True)
    return slim


# RemoteCLIP (Liu et al. 2024): CLIP-L/14 continued on RET-3 + DET-10 + SEG-4 (no fMoW), trained with ITRA, which
# builds the model with open_clip's pretrained='openai' loader (QuickGELU in open_clip 2.x; ITRA's default tag). Measured
# 2026-12-15: RSICD test retrieval mean recall 37.1 with QuickGELU vs 34.5 with nn.GELU (OpenAI CLIP-L 18.4); visual
# tower 2.04% (relative weight norm) from OpenAI's. The file is a plain open_clip state dict (446 keys, fp32).
REMOTECLIP_REPO = "chendelong/RemoteCLIP"
REMOTECLIP_REVISION = "bf1d8a3ccf2ddbf7c875705e46373bfe542bce38"
REMOTECLIP_FILE = "RemoteCLIP-ViT-L-14.pt"


def remoteclip_state_dict_path() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REMOTECLIP_REPO, REMOTECLIP_FILE, revision=REMOTECLIP_REVISION))


def _skyclip_weights() -> tuple[dict, str, Path]:
    path = skyclip_state_dict_path()
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj["state_dict"], obj.get("source"), path


def _remoteclip_weights() -> tuple[dict, str, Path]:
    path = remoteclip_state_dict_path()
    sd = clean_open_clip_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return sd, f"{REMOTECLIP_REPO}@{REMOTECLIP_REVISION}/{REMOTECLIP_FILE}", path


# spec["weights"] -> () -> (open_clip state dict, source, local file)
OPEN_CLIP_WEIGHTS = {"skyclip": _skyclip_weights, "remoteclip": _remoteclip_weights}


def create_open_clip_model(spec: dict, pretrained: bool = True):
    """Full open_clip CLIP model (image + text tower) and its load report."""
    import open_clip

    if spec.get("tiny"):
        def make():
            return open_clip.CLIP(**TINY_CLIP_CFG, init_logit_scale=float(torch.log(torch.tensor(100.0))))
        return _fixed_init(spec["fixed_init_seed"], make).eval(), dict(missing=[], unexpected=[], source="fixed init")
    model = open_clip.create_model(spec["open_clip_name"], pretrained=None)
    if not pretrained:
        return model.eval(), dict(missing=[], unexpected=[], source="random init")
    sd, source, path = OPEN_CLIP_WEIGHTS[spec["weights"]]()
    report = load_exact(model, sd, what=f"{spec['open_clip_name']} <- {path.name}")
    report.update(source=source, file=str(path))
    return model.eval(), report


def open_clip_tokenizer(spec: dict):
    import open_clip

    return open_clip.get_tokenizer("ViT-B-32" if spec.get("tiny") else spec["open_clip_name"])


class OpenCLIPImage(nn.Module):
    """Image tower of an open_clip CLIP: forward(x) == clip.encode_image(x) (projected, unnormalised)."""

    def __init__(self, clip_model):
        super().__init__()
        self.visual = clip_model.visual
        self.num_features = int(clip_model.visual.output_dim)

    def forward(self, x):
        return self.visual(x)

    def set_grad_checkpointing(self, enable: bool = True):
        self.visual.set_grad_checkpointing(enable)


def create_open_clip_backbone(spec: dict, pretrained: bool = True) -> OpenCLIPImage:
    clip, report = create_open_clip_model(spec, pretrained)
    bb = OpenCLIPImage(clip)
    bb.load_report = report
    return bb


# ============================================================================================ satlas (Swin-v2-B)
# torchgeo 0.10.1 Swin_V2_B_Weights.NAIP_RGB_SI_SATLAS: same URL; the '-e4169eb1' suffix is the sha256 prefix
# that torch.hub's check_hash verifies.
SATLAS_URL = ("https://hf.co/torchgeo/satlas/resolve/081d6607431bf36bdb59c223777cbb267131b8f2/"
              "aerial_swinb_si-e4169eb1.pth")


def swin_v2_b_arch():
    """torchvision swin_v2_b architecture with stochastic depth off: every backbone in the matched recipe
    fine-tunes without drop-path (torchvision's swin_v2_b default would be 0.5)."""
    from torchvision.models.swin_transformer import PatchMergingV2, SwinTransformer, SwinTransformerBlockV2

    return SwinTransformer(patch_size=[4, 4], embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32],
                           window_size=[8, 8], stochastic_depth_prob=0.0, block=SwinTransformerBlockV2,
                           downsample_layer=PatchMergingV2)


def tiny_swin_v2():
    from torchvision.models.swin_transformer import PatchMergingV2, SwinTransformer, SwinTransformerBlockV2

    return SwinTransformer(patch_size=[4, 4], embed_dim=16, depths=[1, 1, 1, 1], num_heads=[1, 2, 2, 2],
                           window_size=[8, 8], stochastic_depth_prob=0.0, block=SwinTransformerBlockV2,
                           downsample_layer=PatchMergingV2, num_classes=10)


class SwinPooled(nn.Module):
    """torchvision SwinTransformer without the head: features -> norm -> permute -> avgpool -> flatten."""

    def __init__(self, swin):
        super().__init__()
        self.features, self.norm, self.permute = swin.features, swin.norm, swin.permute
        self.avgpool, self.flatten = swin.avgpool, swin.flatten
        self.num_features = int(swin.norm.normalized_shape[0])
        self.grad_checkpointing = False

    def set_grad_checkpointing(self, enable: bool = True):
        self.grad_checkpointing = bool(enable)

    def forward(self, x):
        ckpt = self.grad_checkpointing and self.training and torch.is_grad_enabled()
        for stage in self.features:
            for m in (stage if isinstance(stage, nn.Sequential) else [stage]):
                x = checkpoint(m, x, use_reentrant=False) if ckpt else m(x)
        return self.flatten(self.avgpool(self.permute(self.norm(x))))


def create_satlas_backbone(spec: dict, pretrained: bool = True) -> SwinPooled:
    if spec.get("tiny"):
        bb = SwinPooled(_fixed_init(spec["fixed_init_seed"], tiny_swin_v2))
        bb.load_report = dict(missing=[], unexpected=[], source="fixed init")
        return bb
    swin = swin_v2_b_arch()
    report = dict(missing=[], unexpected=[], source="random init")
    if pretrained:
        sd = torch.hub.load_state_dict_from_url(SATLAS_URL, model_dir=str(cache_dir() / "satlas"), progress=True,
                                                check_hash=True, map_location="cpu", weights_only=True)
        # the full classifier model, head included, must match exactly; the head is then discarded
        report = load_exact(swin, sd, what="satlas swin_v2_b")
        report.update(source=SATLAS_URL, discarded=["head.weight", "head.bias"])
    bb = SwinPooled(swin)
    bb.load_report = report
    return bb


# ============================================================================================ prithvi
PRITHVI_REPO = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"
PRITHVI_REVISION = "9eb1b1102806593963daa333bcc491b1c6f8562f"
PRITHVI_FILE = "Prithvi_EO_V2_300M.pt"
# config.json "pretrained_cfg" of the repo at PRITHVI_REVISION (bands are HLS: B02 blue, B03 green, B04 red,
# B05 NIR, B06 SWIR1, B07 SWIR2; mean/std in reflectance x 10000).
PRITHVI_300M_CFG = dict(
    img_size=224, num_frames=4, patch_size=[1, 16, 16], in_chans=6, embed_dim=1024, depth=24, num_heads=16,
    decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4, coords_encoding=[],
    coords_scale_learn=False, mask_ratio=0.75, norm_pix_loss=False,
    bands=["B02", "B03", "B04", "B05", "B06", "B07"],
    mean=[1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0],
    std=[2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0],
)
TINY_PRITHVI_CFG = dict(PRITHVI_300M_CFG, img_size=32, embed_dim=32, depth=2, num_heads=2, decoder_embed_dim=16,
                        decoder_depth=1, decoder_num_heads=2)
PRITHVI_BAND_ROLE = {"B02": "blue", "B03": "green", "B04": "red"}
# fMoW pixel p in [0, 1] -> HLS reflectance x 10000 = p * GAIN, i.e. 8-bit true colour read as a linear stretch of
# surface reflectance 0..0.3. Measured on 1,000 stratified fMoW train images (per-channel mean 0.418/0.419/0.392):
# after Prithvi's band normalisation the fMoW mean lands at z = -0.08/-0.04/+0.04 (R/G/B), i.e. on the HLS band means.
PRITHVI_RGB_GAIN = 3000.0


def prithvi_rgb_norm_stats(cfg: dict):
    """(mean, std) in ToTensor's R, G, B order such that Normalize(mean, std)(p) == (p*GAIN - band_mean)/band_std."""
    out_m, out_s = [], []
    for role in ("red", "green", "blue"):
        i = next(j for j, b in enumerate(cfg["bands"]) if PRITHVI_BAND_ROLE.get(b) == role)
        out_m.append(cfg["mean"][i] / PRITHVI_RGB_GAIN)
        out_s.append(cfg["std"][i] / PRITHVI_RGB_GAIN)
    return tuple(out_m), tuple(out_s)


def build_prithvi_encoder(cfg: dict, num_frames: int = 1):
    from .prithvi_mae import PrithviViT

    return PrithviViT(img_size=cfg["img_size"], patch_size=cfg["patch_size"], num_frames=num_frames,
                      in_chans=cfg["in_chans"], embed_dim=cfg["embed_dim"], depth=cfg["depth"],
                      num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"], coords_encoding=cfg["coords_encoding"],
                      coords_scale_learn=cfg["coords_scale_learn"])


def prithvi_encoder_state_dict(ckpt: dict, encoder) -> tuple[dict, dict]:
    """Released MAE checkpoint (4 frames, encoder.* + decoder.*) -> state dict for a T=1 PrithviViT.

    pos_embed is a fixed 3D sin-cos buffer; the T=1 encoder recomputes it at init. We check that it equals the
    checkpoint's frame-0 slice (CLS + first H*W tokens) and leave it out of the returned dict."""
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    dropped = [k for k in sd if not k.startswith("encoder.")]
    pe = enc.pop("pos_embed", None)
    n = encoder.pos_embed.shape[1]
    if pe is None or not torch.allclose(pe[:, :n].float(), encoder.pos_embed.float(), atol=1e-5):
        raise ValueError("checkpoint pos_embed frame-0 slice does not match the recomputed T=1 sin-cos embedding")
    return enc, dict(dropped_non_encoder=len(dropped), dropped_prefixes=sorted({k.split(".")[0] for k in dropped}),
                     pos_embed_check="recomputed T=1 == checkpoint frame 0")


class PrithviRGB(nn.Module):
    """Prithvi-EO-2.0 encoder fed an RGB image.

    Input: (B, 3, H, W) in ToTensor's R, G, B order, already normalised with backbone_spec's mean/std, which equals
    Prithvi's own per-band normalisation of the HLS-scaled pixel (prithvi_rgb_norm_stats, PRITHVI_RGB_GAIN).
    R, G, B go into the bands the config names red (B04), green (B03), blue (B02); NIR/SWIR1/SWIR2 get 0, i.e. the
    band mean after normalisation (fMoW has no such bands). One frame (T=1), no temporal/location coords.
    Output: mean over the encoder's output tokens after the final norm, CLS excluded.
    """

    def __init__(self, encoder, bands):
        super().__init__()
        self.encoder = encoder
        self.bands = tuple(bands)
        slots = {PRITHVI_BAND_ROLE[b]: i for i, b in enumerate(self.bands) if b in PRITHVI_BAND_ROLE}
        if sorted(slots) != ["blue", "green", "red"]:
            raise ValueError(f"band list {bands} lacks one of blue/green/red")
        self.rgb_slots = (slots["red"], slots["green"], slots["blue"])
        self.num_features = int(encoder.embed_dim)
        self.grad_checkpointing = False

    def set_grad_checkpointing(self, enable: bool = True):
        self.grad_checkpointing = bool(enable)

    def to_bands(self, x):
        b, _, h, w = x.shape
        z = x.new_zeros(b, len(self.bands), 1, h, w)
        for c, slot in enumerate(self.rgb_slots):
            z[:, slot, 0] = x[:, c]
        return z

    def forward(self, x):
        enc = self.encoder
        z = self.to_bands(x)
        sample_shape = z.shape[-3:]
        t = enc.patch_embed(z)
        pos = enc.interpolate_pos_encoding(sample_shape)
        t = t + pos[:, 1:, :]
        cls = (enc.cls_token + pos[:, :1, :]).expand(t.shape[0], -1, -1)
        t = torch.cat((cls, t), dim=1)
        ckpt = self.grad_checkpointing and self.training and torch.is_grad_enabled()
        for blk in enc.blocks:
            t = checkpoint(blk, t, use_reentrant=False) if ckpt else blk(t)
        t = enc.norm(t)
        return t[:, 1:].mean(1)


def create_prithvi_backbone(spec: dict, pretrained: bool = True) -> PrithviRGB:
    cfg = spec["config"]
    if spec.get("tiny"):
        bb = PrithviRGB(_fixed_init(spec["fixed_init_seed"], lambda: build_prithvi_encoder(cfg)), cfg["bands"])
        bb.load_report = dict(missing=[], unexpected=[], source="fixed init")
        return bb
    encoder = build_prithvi_encoder(cfg)
    report = dict(missing=[], unexpected=[], source="random init")
    if pretrained:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(PRITHVI_REPO, PRITHVI_FILE, revision=PRITHVI_REVISION)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        sd, info = prithvi_encoder_state_dict(ckpt, encoder)
        # pos_embed is the only allowed missing key: recomputed at init and checked against the checkpoint above
        report = load_exact(encoder, sd, what="prithvi encoder", allow_missing=("pos_embed",))
        report.update(info, source=f"{PRITHVI_REPO}@{PRITHVI_REVISION}/{PRITHVI_FILE}")
    bb = PrithviRGB(encoder, cfg["bands"])
    bb.load_report = report
    return bb
