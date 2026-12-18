#!/usr/bin/env python3
"""
CLIP ViT-B/16 on FMoW-WILDS: zero-shot, linear probe, fine-tuning (FT),
LP-FT and WiSE-FT, with region / year / class breakdowns.

Parthav's half of the CS 670 project (the CLIP pipeline). Arjun's half is the
same pipeline with DINOv2 ViT-B/14.

Stages (run in this order, see README.md):
  prep      build uint8 224x224 caches + label/region/year metadata for eval splits
  base      zero-shot + linear probe (frozen features)
  ft        end-to-end FT.  --init zeroshot (standard CLIP FT), lp (= LP-FT), random
  wise      weight-space interpolation sweep between start point and FT endpoint
  analyze   tables, CIs, figures, results.md
  export    per-run parquet (idx, split, y, pred, logits) in the DINOv2 pipeline's format

Every stage writes per-example predictions to  <out>/preds/<run>.npz  so all
numbers in the report can be recomputed offline.
"""
import argparse, json, os, time, glob, math
import numpy as np

SPLITS = ["id_val", "id_test", "val", "test"]   # val = OOD val, test = OOD test
WORKERS = 2                                      # DataLoader workers for eval; set from --workers
BACKBONE = "clip"                                # set from --backbone: "clip" (OpenAI ViT-B/16), "clip_b32" (OpenAI ViT-B/32),
                                                 # "remoteclip" (RemoteCLIP ViT-B/32) or "prithvi" (Prithvi-EO-2.0-100M-TL)
CLIP_FAMILY = ("clip", "clip_b32", "remoteclip", "skyclip", "clip_b32_laion")  # backbones with a CLIP text tower (zero-shot head available)
BACKBONE_TITLE = {"clip": "CLIP ViT-B/16", "clip_b32": "CLIP ViT-B/32", "remoteclip": "RemoteCLIP ViT-B/32",
                  "skyclip": "SkyCLIP ViT-B/32", "clip_b32_laion": "CLIP ViT-B/32 (LAION-2B)",
                  "prithvi": "Prithvi-EO-2.0-100M-TL"}
REMOTECLIP_ARCH = os.environ.get("REMOTECLIP_ARCH", "ViT-B-32-quickgelu")  # see load_clip
FEAT_DIM = 512                                   # 512 for CLIP, 768 for Prithvi
CACHE_DIR = None                                 # shared uint8 image cache; default <out>/cache
OUT_DIR = None                                   # --out, so load_clip can find Prithvi's feature statistics
ALL_SPLITS = ["train"] + SPLITS
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
TEMPLATES = [
    "a satellite photo of {}.",
    "a satellite image of {}.",
    "an aerial view of {}.",
    "a centered satellite photo of {}.",
    "a overhead satellite image showing {}.",
]


# ----------------------------------------------------------------------------
# helpers (pure torch / numpy, importable for tests)
# ----------------------------------------------------------------------------
def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_ctx(device):
    import torch
    if device.type != "cuda":
        return torch.autocast("cpu", enabled=False), None
    if torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")


def interpolate_state(sd0, sd1, alpha):
    """theta = (1-alpha)*theta0 + alpha*theta1 for every floating point tensor."""
    out = {}
    for k, v0 in sd0.items():
        v1 = sd1[k]
        out[k] = ((1 - alpha) * v0.float() + alpha * v1.float()).to(v0.dtype) if v0.is_floating_point() else v0
    return out


def train_linear_head(Xtr, ytr, Xval, yval, n_classes, wds=(0, 1e-7, 1e-6, 1e-5, 1e-4), iters=300):
    """Multinomial logistic regression with L2 on unit-norm features (L-BFGS).
    Weight decay is picked on the in-distribution validation split only."""
    import torch, torch.nn as nn, torch.nn.functional as F
    best = None
    for wd in wds:
        head = nn.Linear(Xtr.shape[1], n_classes).to(Xtr.device)
        nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
        opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=iters, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(head(Xtr), ytr) + wd * (head.weight ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            acc = (head(Xval).argmax(1) == yval).float().mean().item()
        print(f"  LP wd={wd:g}  id_val acc={acc:.4f}", flush=True)
        if best is None or acc > best[0]:
            best = (acc, wd, {k: v.detach().clone() for k, v in head.state_dict().items()})
    return best


def group_acc(correct, groups, names=None, min_n=1):
    """accuracy per group -> dict name -> (acc, n)"""
    out = {}
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= min_n:
            out[names[g] if names is not None else int(g)] = (float(correct[m].mean()), int(m.sum()))
    return out


def worst_region(correct, region, region_names):
    d = group_acc(correct, region, region_names)
    d = {k: v for k, v in d.items() if k != "Other"}   # WILDS ignores "Other"
    k = min(d, key=lambda r: d[r][0])
    return d[k][0], k


def bootstrap_ci(correct, region, region_names, n=1000, seed=0):
    """95% CI for average acc and worst-region acc (resample within region)."""
    rng = np.random.default_rng(seed)
    avg, wr = [], []
    idx_by_r = {r: np.where(region == r)[0] for r in np.unique(region)}
    for _ in range(n):
        samp = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by_r.values()])
        avg.append(correct[samp].mean())
        wr.append(worst_region(correct[samp], region[samp], region_names)[0])
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(avg), q(wr)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_wilds(root, download):
    # wilds 2.0.1 + pandas>=2: FMoW timestamps mix "...:56Z" and "...:56.643Z", which pandas 2
    # rejects under its inferred single format. Parse as ISO8601 (same timestamps, same splits).
    import pandas as pd
    if not getattr(pd.to_datetime, "_iso_patched", False):
        _orig = pd.to_datetime
        def _to_dt(*args, **kw):
            kw.setdefault("format", "ISO8601"); return _orig(*args, **kw)
        _to_dt._iso_patched = True
        pd.to_datetime = _to_dt
    from wilds import get_dataset
    return get_dataset(dataset="fmow", root_dir=root, download=download)


def cache_paths(out, split):
    d = CACHE_DIR or os.path.join(out, "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{split}.u8"), os.path.join(d, f"{split}_meta.npz")


class CachedSplit:
    """uint8 224x224 memmap -> (tensor uint8 [3,224,224], idx)
    The memmap is opened lazily so the object pickles cheaply into DataLoader
    workers (Windows uses spawn; pickling an open memmap copies the whole array)."""
    def __init__(self, out, split):
        self.f, self.m = cache_paths(out, split)
        meta = np.load(self.m, allow_pickle=True)
        self.y, self.region, self.year = meta["y"], meta["region"], meta["year"]
        self.region_names = list(meta["region_names"])
        self.n = len(self.y)
        self.arr = None

    def __getstate__(self):
        d = dict(self.__dict__); d["arr"] = None; return d

    def __len__(self): return self.n

    def __getitem__(self, i):
        import torch
        if self.arr is None:
            self.arr = np.memmap(self.f, dtype=np.uint8, mode="r", shape=(self.n, 3, 224, 224))
        return torch.from_numpy(np.array(self.arr[i])), i


class XY:
    """WILDS (x, y, metadata) -> (x, y). Module level so it pickles under Windows spawn."""
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        x, y, _ = self.d[i]; return x, y


def make_loader(ds, bs, shuffle=False, workers=2, drop_last=False):
    import torch
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                                       pin_memory=True, drop_last=drop_last)


def norm_gpu(x_u8, device):
    import torch
    x = x_u8.to(device, non_blocking=True).float() / 255.0
    m = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - m) / s


def stage_prep(a):
    import torch, torchvision.transforms as T
    ds = load_wilds(a.data, a.download)
    tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                    T.CenterCrop(224), T.PILToTensor()])
    region_names = ds._metadata_map["region"]
    for split in SPLITS:
        f, m = cache_paths(a.out, split)
        if os.path.exists(m):
            print("cached", split); continue
        sub = ds.get_subset(split, transform=tf)
        n = len(sub)
        arr = np.memmap(f, dtype=np.uint8, mode="w+", shape=(n, 3, 224, 224))
        dl = torch.utils.data.DataLoader(sub, batch_size=128, shuffle=False, num_workers=a.workers)
        i = 0
        t0 = time.time()
        for x, y, md in dl:
            arr[i:i + len(x)] = x.numpy(); i += len(x)
            if (i // 128) % 20 == 0:
                print(f"{split} {i}/{n}  {time.time()-t0:.0f}s", flush=True)
        arr.flush()
        ma = sub.metadata_array.numpy()          # columns: region, year, y
        np.savez(m, y=ma[:, 2], region=ma[:, 0], year=ma[:, 1] + 2002, region_names=np.array(region_names))
        print("done", split, n)


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class PrithviVisual(__import__("torch").nn.Module):
    """Prithvi-EO-2.0-100M-TL encoder (IBM/NASA, MAE-pretrained on multispectral HLS imagery) as an image
    feature extractor. FMoW is RGB only, so the normalized R, G, B channels go into Prithvi's red (B04),
    green (B03) and blue (B02) inputs, and the three NIR/SWIR inputs (B05-B07) are 0, i.e. the pretraining
    band mean after normalization. No time/location coordinates are passed. Feature = mean of the final
    patch tokens (standard for MAE encoders, whose CLS token gets no training signal), standardized per
    dimension with fixed train-set statistics (buffers feat_mu / feat_sd, set once by the base stage).
    MAE features are strongly anisotropic (mean cosine to the mean feature ~0.92), so without this the linear
    probe is badly conditioned; the MAE paper adds a non-affine BatchNorm before the linear head for the same
    reason. The buffers are frozen during FT and identical at both WiSE endpoints."""
    REPO, FILE = "ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL", "Prithvi_EO_V2_100M_TL.pt"

    def __init__(self):
        import sys, torch
        from huggingface_hub import hf_hub_download
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from prithvi_mae import PrithviViT
        super().__init__()
        self.enc = PrithviViT(img_size=224, patch_size=(1, 16, 16), num_frames=1, in_chans=6, embed_dim=768,
                              depth=12, num_heads=12, mlp_ratio=4.0, coords_encoding=["time", "location"],
                              coords_scale_learn=True)
        ck = torch.load(hf_hub_download(self.REPO, self.FILE), map_location="cpu")
        # pos_embed is a fixed sin-cos buffer; the checkpoint's is for 4 frames, ours is rebuilt for 1 frame
        sd = {k[len("encoder."):]: v for k, v in ck.items() if k.startswith("encoder.") and k != "encoder.pos_embed"}
        missing, unexpected = self.enc.load_state_dict(sd, strict=False)
        assert list(missing) == ["pos_embed"] and not unexpected, (missing, unexpected)
        self.register_buffer("feat_mu", torch.zeros(768)); self.register_buffer("feat_sd", torch.ones(768))
        st = os.path.join(OUT_DIR or "", "prithvi_feat_stats.pt")
        if OUT_DIR and os.path.exists(st):
            d = torch.load(st, map_location="cpu"); self.feat_mu.copy_(d["mu"]); self.feat_sd.copy_(d["sd"])
            print(f"prithvi: loaded feature statistics from {st}", flush=True)

    def forward(self, x):
        import torch
        z = torch.zeros_like(x[:, :1])
        x = torch.cat([x[:, 2:3], x[:, 1:2], x[:, 0:1], z, z, z], 1).unsqueeze(2)   # B,6,T=1,H,W
        e = self.enc
        x = e.patch_embed(x) + e.pos_embed[:, 1:, :]
        cls = (e.cls_token + e.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), 1)
        for blk in e.blocks:
            x = blk(x)
        f = e.norm(x)[:, 1:].mean(1).float()   # fp32: the mean subtraction cancels most of the vector
        return (f - self.feat_mu) / self.feat_sd


class _Backbone:
    def __init__(self, visual): self.visual = visual


def load_clip(device):
    if BACKBONE == "prithvi":
        return _Backbone(PrithviVisual().to(device).float()), None, None
    import open_clip
    # OpenAI weights were trained with QuickGELU; plain "ViT-B-16" in open_clip>=2.x builds nn.GELU
    # and silently degrades the features (open_clip warns "QuickGELU mismatch").
    if BACKBONE == "remoteclip":
        # RemoteCLIP (Liu et al., IEEE TGRS 2024): CLIP continually pretrained on ~166k remote-sensing images
        # (RSICD, RSITMD, UCM captions; 10 detection and 4 segmentation datasets turned into captions; no fMoW).
        # Released as an OpenCLIP state dict without an activation flag; REMOTECLIP_ARCH is set by the
        # QuickGELU check in the README (zero-shot ID-val accuracy, never OOD).
        from huggingface_hub import hf_hub_download
        import torch
        model, preprocess_train, _ = open_clip.create_model_and_transforms(REMOTECLIP_ARCH)
        ck = torch.load(hf_hub_download("chendelong/RemoteCLIP", "RemoteCLIP-ViT-B-32.pt"), map_location="cpu")
        msg = model.load_state_dict(ck)
        assert not msg.missing_keys and not msg.unexpected_keys, msg
        tok = open_clip.get_tokenizer(REMOTECLIP_ARCH)
        return model.to(device).float(), preprocess_train, tok
    if BACKBONE == "skyclip":
        # SkyCLIP-50 (Wang et al., AAAI 2024): CLIP ViT-B/32 initialised from LAION-2B (laion2b_e16) and
        # continually pretrained on SkyScript (Google Earth Engine imagery: NAIP, SWISSIMAGE, PNOA, SkySat, ...;
        # fMoW is only an out-of-domain test set there). Converted from the released epoch_20.pt to a plain
        # fp32 state dict (module. prefix stripped) in ckpt_ext/skyclip/. GELU, as in its training config.
        import torch
        model, preprocess_train, _ = open_clip.create_model_and_transforms("ViT-B-32")
        ck = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ckpt_ext", "skyclip",
                                     "skyclip_vitb32_top50pct_state.pt"), map_location="cpu", weights_only=True)
        msg = model.load_state_dict(ck)
        assert not msg.missing_keys and not msg.unexpected_keys, msg
        return model.to(device).float(), preprocess_train, open_clip.get_tokenizer("ViT-B-32")
    if BACKBONE == "clip_b32_laion":   # SkyCLIP's initialisation: the matched general-purpose control
        model, preprocess_train, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_e16")
        return model.to(device).float(), preprocess_train, open_clip.get_tokenizer("ViT-B-32")
    arch = "ViT-B-32-quickgelu" if BACKBONE == "clip_b32" else "ViT-B-16-quickgelu"
    model, preprocess_train, _ = open_clip.create_model_and_transforms(arch, pretrained="openai")
    tok = open_clip.get_tokenizer(arch)
    return model.to(device).float(), preprocess_train, tok


def class_names():
    from wilds.datasets.fmow_dataset import categories
    return [c.replace("_", " ") for c in categories]


def zeroshot_head(model, tok, device):
    import torch, torch.nn as nn
    names = class_names()
    with torch.no_grad():
        embs = []
        for c in names:
            t = tok([tp.format(c) for tp in TEMPLATES]).to(device)
            e = model.encode_text(t).float()
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0); e = e / e.norm()
            embs.append(e)
        W = torch.stack(embs)
    head = nn.Linear(W.shape[1], len(names)).to(device)
    head.weight.data = model.logit_scale.exp().item() * W
    head.bias.data.zero_()
    return head


class Clf(__import__("torch").nn.Module):
    def __init__(self, visual, head, scale=1.0):
        super().__init__()
        self.visual, self.head, self.scale = visual, head, scale   # scale: fixed logit temperature (argmax-invariant)

    def forward(self, x):
        f = self.visual(x)
        f = f / f.norm(dim=-1, keepdim=True)
        return self.head(f) * self.scale if self.scale != 1.0 else self.head(f)


@__import__("torch").no_grad()
def predict(clf, ds, device, bs=256, workers=None):
    import torch
    workers = WORKERS if workers is None else workers
    clf.eval()
    ctx, _ = amp_ctx(device)
    preds = np.zeros(len(ds), dtype=np.int16)
    for x, idx in make_loader(ds, bs, workers=workers):
        with ctx:
            lg = clf(norm_gpu(x, device))
        preds[idx.numpy()] = lg.argmax(1).cpu().numpy()
    return preds


def save_preds(out, run, preds_by_split):
    d = os.path.join(out, "preds"); os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, run + ".npz"), **preds_by_split)


def eval_run(out, run, clf, device, data):
    preds = {s: predict(clf, data[s], device) for s in SPLITS}
    save_preds(out, run, preds)
    msg = "  ".join(f"{s}={float((preds[s]==data[s].y).mean()):.4f}" for s in SPLITS)
    print(f"[{run}] {msg}", flush=True)
    return preds


def load_data(out):
    return {s: CachedSplit(out, s) for s in SPLITS}


# ----------------------------------------------------------------------------
# stage: base  (zero-shot + linear probe)
# ----------------------------------------------------------------------------
@__import__("torch").no_grad()
def extract(model_visual, loader, device, unit=True):
    import torch
    model_visual.eval()
    ctx, _ = amp_ctx(device)
    feats, ys = [], []
    for x, y in loader:
        with ctx:
            f = model_visual(norm_gpu(x, device) if x.dtype == torch.uint8 else x.to(device)).float()
        feats.append((f / f.norm(dim=-1, keepdim=True) if unit else f).cpu()); ys.append(y)
    return torch.cat(feats), torch.cat(ys)


def stage_base(a):
    import torch, torchvision.transforms as T
    dev = get_device()
    model, _, tok = load_clip(dev)
    data = load_data(a.out)
    if BACKBONE in CLIP_FAMILY:   # Prithvi has no text tower, so no zero-shot head
        zs = zeroshot_head(model, tok, dev)
        torch.save(zs.state_dict(), os.path.join(a.out, "head_zeroshot.pt"))
        clf = Clf(model.visual, zs)
        eval_run(a.out, "zeroshot", clf, dev, data)

    # frozen features for the train split (val-style transform) and eval splits
    # cache name includes the subset size so a dry-run cache is never reused by the full run
    feat_f = os.path.join(a.out, f"feats_{'raw_' if BACKBONE == 'prithvi' else ''}{a.train_subset or 'full'}.pt")
    unit = BACKBONE != "prithvi"
    if os.path.exists(feat_f):
        F_ = torch.load(feat_f)
    else:
        ds = load_wilds(a.data, False)
        tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                        T.ToTensor(), T.Normalize(MEAN, STD)])
        tr = ds.get_subset("train", transform=tf)
        tr = subset_of(tr, a.train_subset, seed=0)
        F_ = {}
        F_["train"] = extract(model.visual, make_loader(XY(tr), 256, workers=a.workers), dev, unit=unit)
        for s in ["id_val"]:
            F_[s] = extract(model.visual, make_loader(_LabelWrap(data[s]), 256, workers=a.workers), dev, unit=unit)
        torch.save(F_, feat_f)
    if BACKBONE == "prithvi":
        # features above are raw (unit=False); fix per-dim statistics on train, store them in the model
        mu, sdv = F_["train"][0].mean(0), F_["train"][0].std(0).clamp_min(1e-6)
        torch.save({"mu": mu, "sd": sdv}, os.path.join(a.out, "prithvi_feat_stats.pt"))
        model.visual.feat_mu.copy_(mu.to(dev)); model.visual.feat_sd.copy_(sdv.to(dev))
        def _std(X):
            Z = (X - mu) / sdv; return Z / Z.norm(dim=-1, keepdim=True)
        F_ = {k: (_std(v[0]), v[1]) for k, v in F_.items()}
    Xtr, ytr = F_["train"][0].to(dev), F_["train"][1].to(dev)
    Xv, yv = F_["id_val"][0].to(dev), F_["id_val"][1].to(dev)
    wds = [0, 1e-7, 1e-6, 1e-5, 1e-4]
    acc, wd, sd = train_linear_head(Xtr, ytr, Xv, yv, 62, wds=wds)
    while wd == wds[-1] and wd < 1e-1:      # best wd on the upper edge of the grid: extend by 10x (same rule as lr)
        wds.append(wd * 10); print(f"  LP: best wd on grid edge, extending to {wds[-1]:g}", flush=True)
        acc, wd, sd = train_linear_head(Xtr, ytr, Xv, yv, 62, wds=wds)
    print(f"LP: chose wd={wd:g} (id_val {acc:.4f})")
    lp = torch.nn.Linear(FEAT_DIM, 62).to(dev); lp.load_state_dict(sd)
    torch.save(lp.state_dict(), os.path.join(a.out, "head_lp.pt"))
    json.dump({"lp_wd": wd, "lp_id_val": acc}, open(os.path.join(a.out, "lp_info.json"), "w"))
    eval_run(a.out, "linprobe", Clf(model.visual, lp), dev, data)


class _LabelWrap:
    def __init__(self, cs): self.cs = cs
    def __len__(self): return len(self.cs)
    def __getitem__(self, i):
        x, _ = self.cs[i]; return x, int(self.cs.y[i])


def subset_of(ds, n, seed=0):
    import torch
    if not n or n >= len(ds):
        return ds
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    return torch.utils.data.Subset(ds, idx.tolist())


# ----------------------------------------------------------------------------
# stage: ft  (FT / LP-FT)
# ----------------------------------------------------------------------------
def stage_ft(a):
    import torch, torch.nn as nn, torch.nn.functional as F, torchvision.transforms as T
    dev = get_device()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model, _, tok = load_clip(dev)
    data = load_data(a.out)
    head = nn.Linear(FEAT_DIM, 62).to(dev)
    if a.init == "zeroshot":
        head.load_state_dict(torch.load(os.path.join(a.out, "head_zeroshot.pt")))
        name = f"ft_zs{a.suffix}_s{a.seed}"
    elif a.init == "lp":
        head.load_state_dict(torch.load(os.path.join(a.out, "head_lp.pt")))
        name = f"lpft{a.suffix}_s{a.seed}"
    else:
        name = f"ft_rand{a.suffix}_s{a.seed}"
    clf = Clf(model.visual, head, scale=a.logit_scale)

    ds = load_wilds(a.data, False)
    ttf = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                     T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
    tr = subset_of(ds.get_subset("train", transform=ttf), a.train_subset, seed=0)

    dl = torch.utils.data.DataLoader(XY(tr), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    print(f"{name}: n_train={len(tr)} bs={a.bs} accum={a.accum} eff_bs={a.bs*a.accum} "
          f"epochs={a.epochs} lr={a.lr} wd={a.wd} warmup={a.warmup}", flush=True)
    steps = a.epochs * len(dl) // a.accum
    opt = torch.optim.AdamW(clf.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    ctx, scaler = amp_ctx(dev)
    step = 0
    for ep in range(a.epochs):
        clf.train(); t0 = time.time(); tot = 0.0
        opt.zero_grad(set_to_none=True)   # drop any partial accumulation left from the previous epoch
        for i, (x, y) in enumerate(dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with ctx:
                loss = F.cross_entropy(clf(x), y) / a.accum
            (scaler.scale(loss) if scaler else loss).backward()
            tot += loss.item() * a.accum
            if (i + 1) % a.accum == 0:
                if scaler: scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
                if scaler: scaler.step(opt); scaler.update()
                else: opt.step()
                opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if i % 100 == 0:
                print(f"{name} ep{ep} it{i}/{len(dl)} loss={tot/(i+1):.4f} {time.time()-t0:.0f}s", flush=True)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"{name}: non-finite loss at epoch {ep} it {i}")
        mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0
        print(f"{name} epoch {ep} train time {time.time()-t0:.0f}s  peak VRAM {mem:.2f} GiB", flush=True)
        p = predict(clf, data["id_val"], dev, workers=a.workers)
        print(f"{name} epoch {ep}: id_val acc={(p==data['id_val'].y).mean():.4f}", flush=True)
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    torch.save({"visual": clf.visual.state_dict(), "head": clf.head.state_dict()},
               os.path.join(a.out, "ckpt", name + ".pt"))
    eval_run(a.out, name, clf, dev, data)


# ----------------------------------------------------------------------------
# stage: wise  (weight-space ensembling)
# ----------------------------------------------------------------------------
def stage_wise(a):
    import torch, torch.nn as nn
    dev = get_device()
    model, _, _ = load_clip(dev)
    data = load_data(a.out)
    v0 = {k: v.clone() for k, v in model.visual.state_dict().items()}
    if a.init == "zeroshot":
        h0 = torch.load(os.path.join(a.out, "head_zeroshot.pt")); ftn, tag = f"ft_zs{a.suffix}_s{a.seed}", f"wise_zs{a.suffix}_s{a.seed}"
        start = "zeroshot"
    else:
        h0 = torch.load(os.path.join(a.out, "head_lp.pt")); ftn, tag = f"lpft{a.suffix}_s{a.seed}", f"wise_lp{a.suffix}_s{a.seed}"
        start = "linprobe"
    ck = torch.load(os.path.join(a.out, "ckpt", ftn + ".pt"), map_location=dev)
    head = nn.Linear(FEAT_DIM, 62).to(dev)
    clf = Clf(model.visual, head)
    pdir = os.path.join(a.out, "preds")
    if a.verify_endpoints:
        # interpolate at exactly 0 and 1 and check we reproduce the start / FT predictions
        for al, src in [(0.0, start), (1.0, ftn)]:
            model.visual.load_state_dict(interpolate_state(v0, ck["visual"], al))
            clf.head.load_state_dict(interpolate_state(h0, ck["head"], al))
            p = predict(clf, data["id_val"], dev)
            ref = np.load(os.path.join(pdir, src + ".npz"))["id_val"]
            print(f"[verify] alpha={al}: agreement with {src} on id_val = {(p == ref).mean():.6f} "
                  f"(acc {(p == data['id_val'].y).mean():.4f} vs {(ref == data['id_val'].y).mean():.4f})", flush=True)
    for al in a.alphas:
        run = f"{tag}_a{al:.2f}"
        if al <= 0 or al >= 1:     # endpoints already evaluated
            src = start if al <= 0 else ftn
            np.savez_compressed(os.path.join(pdir, run + ".npz"), **dict(np.load(os.path.join(pdir, src + ".npz"))))
            continue
        model.visual.load_state_dict(interpolate_state(v0, ck["visual"], al))
        clf.head.load_state_dict(interpolate_state(h0, ck["head"], al))
        eval_run(a.out, run, clf, dev, data)


# ----------------------------------------------------------------------------
# stage: crosscheck  (our metrics vs WILDS' own evaluator)
# ----------------------------------------------------------------------------
def stage_crosscheck(a):
    import torch, pandas as pd
    # WILDS' avg_over_groups needs torch_scatter (no wheels for recent torch on Windows).
    # Drop-in pure-torch scatter-mean with identical semantics (empty group -> 0).
    import wilds.common.utils as wu, wilds.common.metrics.metric as wm
    def _avg_over_groups(v, g, n_groups):
        cnt = wu.get_counts(g, n_groups)
        s = torch.zeros(n_groups, dtype=v.dtype, device=v.device).index_add_(0, g, v)
        return s / cnt.clamp(min=1).to(v.dtype), cnt
    wu.avg_over_groups = wm.avg_over_groups = _avg_over_groups
    ds = load_wilds(a.data, False)
    runs = a.runs or [os.path.basename(f)[:-4] for f in sorted(glob.glob(os.path.join(a.out, "preds", "*.npz")))]
    rows = []
    for s in SPLITS:
        sub = ds.get_subset(s)
        md = sub.metadata_array
        y_true = sub.y_array
        meta = np.load(cache_paths(a.out, s)[1], allow_pickle=True)
        # the cache labels / region / year must be in exactly the WILDS order
        assert np.array_equal(meta["y"], y_true.numpy()), f"label order mismatch in {s}"
        assert np.array_equal(meta["region"], md[:, 0].numpy()), f"region mismatch in {s}"
        assert np.array_equal(meta["year"], md[:, 1].numpy() + 2002), f"year mismatch in {s}"
        rn = list(meta["region_names"])
        for r in runs:
            p = np.load(os.path.join(a.out, "preds", r + ".npz"))[s].astype(np.int64)
            w, _ = ds.eval(torch.from_numpy(p), y_true, md)
            c = p == meta["y"]
            ours = {"acc_avg": c.mean(), "acc_worst_region": worst_region(c, meta["region"], rn)[0],
                    "acc_worst_year": min(v[0] for v in group_acc(c, meta["year"]).values())}
            for k, v in ours.items():
                rows.append({"run": r, "split": s, "metric": k, "ours": float(v), "wilds": float(w[k]),
                             "abs_diff": abs(float(v) - float(w[k]))})
    df = pd.DataFrame(rows)
    res = os.path.join(a.out, "results"); os.makedirs(res, exist_ok=True)
    df.to_csv(os.path.join(res, "crosscheck_wilds_eval.csv"), index=False)
    print(df.to_string())
    print(f"max |ours - wilds| = {df.abs_diff.max():.2e}  ->  {'OK' if df.abs_diff.max() < 1e-6 else 'MISMATCH'}")


# ----------------------------------------------------------------------------
# stage: export  (shared prediction format with the DINOv2 pipeline)
#   <export_dir>/<run>/preds_<split>.parquet  with columns
#   idx (row in rgb_metadata.csv), split, y, pred, logits[62]
# ----------------------------------------------------------------------------
@__import__("torch").no_grad()
def predict_logits(clf, ds, device, bs=256, workers=None):
    workers = WORKERS if workers is None else workers
    clf.eval()
    ctx, _ = amp_ctx(device)
    out = np.zeros((len(ds), 62), dtype=np.float32)
    for x, idx in make_loader(ds, bs, workers=workers):
        with ctx:
            lg = clf(norm_gpu(x, device))
        out[idx.numpy()] = lg.float().cpu().numpy()
    return out


def wilds_rows(data_root):
    """split -> row index in rgb_metadata.csv, in the same order as our caches."""
    ds = load_wilds(data_root, False)
    rows = {}
    for s in SPLITS:
        sub = ds.get_subset(s)
        rows[s] = (ds.full_idxs[np.asarray(sub.indices)], ds.y_array[np.asarray(sub.indices)].numpy())
    return rows


def build_clf_for_run(run, out, model, v0, heads, device):
    """Rebuild the classifier that produced <run> (zeroshot, linprobe, FT/LP-FT ckpt, or WiSE alpha)."""
    import torch, torch.nn as nn, re
    head = nn.Linear(FEAT_DIM, 62).to(device)
    clf = Clf(model.visual, head)
    if run in ("zeroshot", "linprobe"):
        model.visual.load_state_dict(v0); head.load_state_dict(heads[run]); return clf
    m = re.fullmatch(r"wise_(zs|lp)(.*)_s(\d+)_a([0-9.]+)", run)
    if m:
        kind, suf, seed, al = m.group(1), m.group(2), m.group(3), float(m.group(4))
        ftn = f"{'ft_zs' if kind == 'zs' else 'lpft'}{suf}_s{seed}"
        ck = torch.load(os.path.join(out, "ckpt", ftn + ".pt"), map_location=device)
        h0 = heads["zeroshot" if kind == "zs" else "linprobe"]
        model.visual.load_state_dict(interpolate_state(v0, ck["visual"], al))
        head.load_state_dict(interpolate_state(h0, ck["head"], al))
        return clf
    ck = torch.load(os.path.join(out, "ckpt", run + ".pt"), map_location=device)
    model.visual.load_state_dict(ck["visual"]); head.load_state_dict(ck["head"])
    m = re.search(r"_ls(\d+)", run)          # trained with --logit_scale N: export logits on the same scale
    if m: clf.scale = float(m.group(1))
    return clf


def stage_export(a):
    import torch, pyarrow as pa, pyarrow.parquet as pq
    dev = get_device()
    model, _, _ = load_clip(dev)
    v0 = {k: v.clone() for k, v in model.visual.state_dict().items()}
    heads = {h: torch.load(os.path.join(a.out, f), map_location=dev)
             for h, f in [("zeroshot", "head_zeroshot.pt"), ("linprobe", "head_lp.pt")]
             if os.path.exists(os.path.join(a.out, f))}
    data = load_data(a.out)
    rows = wilds_rows(a.data)
    for s in SPLITS:   # cache order must match WILDS subset order
        assert (rows[s][1] == data[s].y).all(), f"label mismatch between cache and WILDS for {s}"
    root = a.export_dir or os.path.join(a.out, "outputs")
    pdir = os.path.join(a.out, "preds")
    runs = a.runs or sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(pdir, "*.npz")))
    runs = sorted(runs, key=lambda r: r.startswith("wise_"))   # sources before WiSE endpoints
    for run in runs:
        d = os.path.join(root, run)
        if all(os.path.exists(os.path.join(d, f"preds_{s}.parquet")) for s in SPLITS):
            print("exists", run); continue
        os.makedirs(d, exist_ok=True)
        m = __import__("re").fullmatch(r"wise_(zs|lp)(.*)_s(\d+)_a(0\.00|1\.00)", run)
        if m:   # WiSE endpoints are exactly the start / FT runs: copy their files
            src = ("zeroshot" if m.group(1) == "zs" else "linprobe") if m.group(4) == "0.00" else                   f"{'ft_zs' if m.group(1) == 'zs' else 'lpft'}{m.group(2)}_s{m.group(3)}"
            if all(os.path.exists(os.path.join(root, src, f"preds_{s}.parquet")) for s in SPLITS):
                import shutil
                for s in SPLITS:
                    shutil.copyfile(os.path.join(root, src, f"preds_{s}.parquet"), os.path.join(d, f"preds_{s}.parquet"))
                print(f"[export {run}] copied from {src}", flush=True); continue
        clf = build_clf_for_run(run, a.out, model, v0, heads, dev)
        ref = np.load(os.path.join(pdir, run + ".npz")) if os.path.exists(os.path.join(pdir, run + ".npz")) else None
        msg = []
        for s in SPLITS:
            lg = predict_logits(clf, data[s], dev)
            pred = lg.argmax(1)
            n = len(pred)
            tbl = pa.table({
                "idx": pa.array(rows[s][0].astype(np.int64)),
                "split": pa.array([s] * n),
                "y": pa.array(data[s].y.astype(np.int64)),
                "pred": pa.array(pred.astype(np.int64)),
                "logits": pa.FixedSizeListArray.from_arrays(pa.array(lg.ravel()), 62),
            })
            pq.write_table(tbl, os.path.join(d, f"preds_{s}.parquet"))
            agree = f" agree={float((pred == ref[s]).mean()):.5f}" if ref is not None else ""
            msg.append(f"{s}={float((pred == data[s].y).mean()):.4f}{agree}")
        print(f"[export {run}] " + "  ".join(msg), flush=True)


# ----------------------------------------------------------------------------
# stage: analyze
# ----------------------------------------------------------------------------
def stage_analyze(a):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = a.out
    res = os.path.join(out, "results"); os.makedirs(res, exist_ok=True)
    meta = {s: np.load(cache_paths(out, s)[1], allow_pickle=True) for s in SPLITS}
    rn = list(meta["test"]["region_names"])
    cn = class_names()
    runs = {os.path.basename(f)[:-4]: dict(np.load(f)) for f in sorted(glob.glob(os.path.join(out, "preds", "*.npz")))}
    corr = lambda r, s: (runs[r][s] == meta[s]["y"])

    # ---- per-run summary
    rows = []
    for r in runs:
        row = {"run": r}
        for s in SPLITS:
            row[f"acc_{s}"] = corr(r, s).mean()
        c = corr(r, "test")
        row["test_worst_region"], row["test_worst_region_name"] = worst_region(c, meta["test"]["region"], rn)
        yy = group_acc(c, meta["test"]["year"])
        row["test_worst_year"] = min(v[0] for v in yy.values())
        row["gap_id_minus_ood"] = row["acc_id_test"] - row["acc_test"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "per_run.csv"), index=False)

    # ---- method table: mean +- std over seeds
    def method(r):
        if r in ("zeroshot", "linprobe"): return r
        if r.startswith("wise_"): return None
        return r.rsplit("_s", 1)[0]
    df["method"] = df["run"].map(method)

    # WiSE-FT enters the main table at the alpha chosen on ID val (mean id_val acc over seeds).
    # Endpoints are excluded from the choice only if they win; we keep the full grid incl. 0 and 1.
    sw = df[df["run"].str.startswith("wise_")].copy()
    wise_pick = {}
    if len(sw):
        sw["family"] = sw["run"].str.extract(r"wise_(zs|lp)_")[0]
        sw["alpha"] = sw["run"].str.extract(r"_a([0-9.]+)$")[0].astype(float)
        sw["seed"] = sw["run"].str.extract(r"_s(\d+)_a")[0].astype(int)
        for fam, g in sw.groupby("family"):
            m = g.groupby("alpha")["acc_id_val"].mean()
            wise_pick[fam] = float(m.idxmax())
            sel = g["alpha"] == wise_pick[fam]
            df.loc[g.index[sel], "method"] = f"wise_{fam}(a={wise_pick[fam]:.1f},IDval)"
    mt = df.dropna(subset=["method"]).groupby("method").agg(
        n_seeds=("run", "count"),
        id_test=("acc_id_test", "mean"), id_test_std=("acc_id_test", "std"),
        ood_test=("acc_test", "mean"), ood_test_std=("acc_test", "std"),
        ood_val=("acc_val", "mean"),
        worst_region=("test_worst_region", "mean"), worst_region_std=("test_worst_region", "std"),
        worst_year=("test_worst_year", "mean")).reset_index()
    mt.to_csv(os.path.join(res, "method_table.csv"), index=False)

    # ---- bootstrap CIs on the single-run methods and first seed of the rest
    ci_rows = []
    ci_runs = [x for x in runs if method(x) is not None and (x in ("zeroshot", "linprobe") or x.endswith("_s0"))]
    ci_runs += [f"wise_{fam}_s0_a{al:.2f}" for fam, al in wise_pick.items() if f"wise_{fam}_s0_a{al:.2f}" in runs]
    for r in ci_runs:
        c = corr(r, "test")
        (a_lo, a_hi), (w_lo, w_hi) = bootstrap_ci(c, meta["test"]["region"], rn)
        ci_rows.append({"run": r, "ood_acc": c.mean(), "ood_lo": a_lo, "ood_hi": a_hi,
                        "worst_region_acc": worst_region(c, meta["test"]["region"], rn)[0],
                        "wr_lo": w_lo, "wr_hi": w_hi})
    pd.DataFrame(ci_rows).to_csv(os.path.join(res, "bootstrap_ci.csv"), index=False)

    # ---- WiSE sweep: mean over seeds per (family, alpha)
    if len(sw):
        cols = ["acc_id_val", "acc_id_test", "acc_val", "acc_test", "test_worst_region", "test_worst_year"]
        sg = sw.groupby(["family", "alpha"])[cols].mean().reset_index()
        sd_ = sw.groupby(["family", "alpha"])[cols].std().reset_index()
        sg = sg.merge(sd_, on=["family", "alpha"], suffixes=("", "_std"))
        sg["n_seeds"] = sw.groupby(["family", "alpha"]).size().values
        sg.to_csv(os.path.join(res, "wise_sweep.csv"), index=False)
        picks = []
        for fam, g in sg.groupby("family"):
            for crit, col in [("id_val", "acc_id_val"), ("ood_val", "acc_val")]:
                b = g.loc[g[col].idxmax()]
                picks.append({"family": fam, "alpha_chosen_on": crit, "alpha": b["alpha"],
                              "id_test": b["acc_id_test"], "ood_test": b["acc_test"],
                              "worst_region": b["test_worst_region"], "worst_year": b["test_worst_year"]})
        pd.DataFrame(picks).to_csv(os.path.join(res, "wise_selected.csv"), index=False)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for fam, g in sg.groupby("family"):
            lab = {"zs": "WiSE-FT (zero-shot start)", "lp": "WiSE-FT (LP start)"}[fam]
            ax[0].plot(g["acc_id_test"], g["acc_test"], "o-", label=lab)
            for _, rr in g.iterrows():
                ax[0].annotate(f"{rr['alpha']:.1f}", (rr["acc_id_test"], rr["acc_test"]), fontsize=6)
            ax[1].plot(g["alpha"], g["test_worst_region"], "o-", label=lab)
        ax[0].set_xlabel("ID test accuracy"); ax[0].set_ylabel("OOD test accuracy"); ax[0].legend()
        ax[0].set_title("ID vs OOD along the interpolation path")
        ax[1].set_xlabel("mixing coefficient alpha"); ax[1].set_ylabel("OOD worst-region accuracy")
        ax[1].set_title("Worst-region accuracy vs alpha")
        plt.tight_layout(); plt.savefig(os.path.join(res, "wise_curve.png"), dpi=160); plt.close()

    # ---- region / year / class breakdowns for headline methods
    heads = [r for r in ["zeroshot", "linprobe", "ft_zs_s0", "lpft_s0"] if r in runs]
    if sw.shape[0]:
        for fam in ["zs", "lp"]:
            g = sg[sg["family"] == fam]
            if len(g):   # breakdown uses the ID-val-selected alpha (the protocol's primary choice)
                heads.append(f"wise_{fam}_s0_a{wise_pick[fam]:.2f}")
    heads = [h for h in heads if h in runs]
    reg_rows, yr_rows = [], []
    for r in heads:
        for s in ["id_test", "test"]:
            c = corr(r, s)
            for k, (acc, n) in group_acc(c, meta[s]["region"], rn).items():
                reg_rows.append({"run": r, "split": s, "region": k, "acc": acc, "n": n})
            for k, (acc, n) in group_acc(c, meta[s]["year"]).items():
                yr_rows.append({"run": r, "split": s, "year": k, "acc": acc, "n": n})
    reg = pd.DataFrame(reg_rows); yr = pd.DataFrame(yr_rows)
    reg.to_csv(os.path.join(res, "by_region.csv"), index=False)
    yr.to_csv(os.path.join(res, "by_year.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in heads:
        d = yr[(yr.run == r) & (yr.split == "test")]
        ax[0].plot(d["year"], d["acc"], "o-", label=r)
        d2 = yr[(yr.run == r)]
    ax[0].set_title("OOD test accuracy by year"); ax[0].set_xlabel("year"); ax[0].legend(fontsize=6)
    piv = reg[(reg.split == "test") & (reg.region != "Other")].pivot(index="region", columns="run", values="acc")
    piv.plot.bar(ax=ax[1], width=0.85); ax[1].set_title("OOD test accuracy by region"); ax[1].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(res, "by_year_region.png"), dpi=160); plt.close()

    # ID-test accuracy by year (all years) to separate "temporal drift" from "year is harder"
    fig, ax = plt.subplots(figsize=(7, 4))
    for r in heads:
        d = yr[(yr.run == r) & (yr.split == "id_test")]
        ax.plot(d["year"], d["acc"], "o-", label=r)
    ax.set_title("ID test accuracy by year (2002-2013)"); ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(res, "id_by_year.png"), dpi=160); plt.close()

    # ---- which classes hurt the worst region, and what they get confused with
    cls_rows, conf_rows = [], []
    for r in heads:
        y = meta["test"]["y"]; p = runs[r]["test"]; rg = meta["test"]["region"]
        c = (p == y)
        wr_acc, wr_name = worst_region(c, rg, rn)
        wr_idx = rn.index(wr_name)
        for k in range(62):
            m_all = y == k; m_wr = m_all & (rg == wr_idx)
            if m_wr.sum() >= 10:
                cls_rows.append({"run": r, "worst_region": wr_name, "class": cn[k], "n_in_region": int(m_wr.sum()),
                                 "acc_in_region": float(c[m_wr].mean()), "acc_all_regions": float(c[m_all].mean()),
                                 "drop": float(c[m_all].mean() - c[m_wr].mean())})
        m = (rg == wr_idx) & ~c
        pairs = pd.Series(list(zip(y[m], p[m]))).value_counts().head(10)
        for (t, q), n in pairs.items():
            conf_rows.append({"run": r, "region": wr_name, "true": cn[t], "predicted": cn[q], "count": int(n)})
    pd.DataFrame(cls_rows).sort_values(["run", "drop"], ascending=[True, False]).to_csv(
        os.path.join(res, "class_drop_worst_region.csv"), index=False)
    pd.DataFrame(conf_rows).to_csv(os.path.join(res, "top_confusions_worst_region.csv"), index=False)

    # ---- markdown report
    f = lambda x: f"{100*x:.1f}"
    L = [f"# {BACKBONE_TITLE[BACKBONE]} on FMoW-WILDS: results\n", "All numbers are accuracy (%) from per-example predictions.\n",
         "## Main table (mean over seeds where available)\n",
         "| Method | seeds | ID test | OOD test | OOD worst-region | OOD worst-year |", "|---|---|---|---|---|---|"]
    for _, r in mt.iterrows():
        sd = lambda m, s: f"{f(m)}" + (f" ± {100*s:.1f}" if r.n_seeds > 1 and not np.isnan(s) else "")
        L.append(f"| {r.method} | {int(r.n_seeds)} | {sd(r.id_test, r.id_test_std)} | {sd(r.ood_test, r.ood_test_std)} "
                 f"| {sd(r.worst_region, r.worst_region_std)} | {f(r.worst_year)} |")
    if len(sw):
        L += ["\n## WiSE-FT: alpha chosen on validation\n", "| start | alpha picked on | alpha | ID test | OOD test | worst-region |",
              "|---|---|---|---|---|---|"]
        for _, r in pd.read_csv(os.path.join(res, "wise_selected.csv")).iterrows():
            L.append(f"| {r.family} | {r.alpha_chosen_on} | {r.alpha:.2f} | {f(r.id_test)} | {f(r.ood_test)} | {f(r.worst_region)} |")
    L += ["\n## Bootstrap 95% CIs (OOD test)\n", "| run | OOD acc | CI | worst-region | CI |", "|---|---|---|---|---|"]
    for _, r in pd.read_csv(os.path.join(res, "bootstrap_ci.csv")).iterrows():
        L.append(f"| {r.run} | {f(r.ood_acc)} | [{f(r.ood_lo)}, {f(r.ood_hi)}] | {f(r.worst_region_acc)} | [{f(r.wr_lo)}, {f(r.wr_hi)}] |")
    L += ["\nFigures: wise_curve.png, by_year_region.png, id_by_year.png. "
          "Tables: by_region.csv, by_year.csv, class_drop_worst_region.csv, top_confusions_worst_region.csv.\n"]
    open(os.path.join(res, "results.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prep", "base", "ft", "wise", "analyze", "crosscheck", "export"])
    p.add_argument("--data", default="/content/data")
    p.add_argument("--out", default="/content/out")
    p.add_argument("--download", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--train_subset", type=int, default=0, help="0 = full train split")
    p.add_argument("--init", default="zeroshot", choices=["zeroshot", "lp", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--suffix", default="", help="run-name suffix, e.g. _lr1e-05 for lr-grid runs (ft / wise)")
    p.add_argument("--export_dir", default=None, help="export: output root (default <out>/outputs)")
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--alphas", type=float, nargs="+", default=[0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    p.add_argument("--verify_endpoints", action="store_true",
                   help="wise: actually evaluate interpolation at alpha=0 and 1 on id_val and compare to the endpoints")
    p.add_argument("--runs", nargs="+", default=None, help="crosscheck: runs to compare against WILDS dataset.eval")
    p.add_argument("--backbone", default="clip", choices=["clip", "clip_b32", "remoteclip", "skyclip", "clip_b32_laion", "prithvi"])
    p.add_argument("--logit_scale", type=float, default=1.0,
                   help="ft: fixed multiplier on the logits during training (diagnostic for random-head FT; does not change argmax)")
    p.add_argument("--cache_dir", default=None, help="shared uint8 image cache (default <out>/cache)")
    a = p.parse_args()
    if a.backbone == "prithvi" and a.init == "zeroshot" and a.stage in ("ft", "wise"):
        p.error("prithvi has no zero-shot head: use --init lp or --init random")
    globals().update(WORKERS=a.workers, BACKBONE=a.backbone, FEAT_DIM=768 if a.backbone == "prithvi" else 512,
                     CACHE_DIR=a.cache_dir, OUT_DIR=a.out)
    os.makedirs(a.out, exist_ok=True)
    globals()["stage_" + a.stage](a)


if __name__ == "__main__":
    main()
