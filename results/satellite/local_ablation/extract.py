"""One forward pass per config over fixed stratified seed-0 subsets (3000 train, 1000 id_val, 1000 test);
all readouts of a config come from the same pass. Writes feats/<cfg>.npz."""
import sys, time, json, numpy as np, torch
sys.path.insert(0, "/Users/arjuns/Documents/670/project/code")
torch.set_num_threads(4)
from pathlib import Path
from rft.data import FMoWDataset, load_metadata, stratified_subset, build_transform
from rft.models import create_backbone, backbone_spec

IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
FMOW = ((0.416, 0.419, 0.391), (0.250, 0.246, 0.251))
CFGS = {
    "web_224":      ("dinov3_vitl16_web", 224, "model"),
    "web_448":      ("dinov3_vitl16_web", 448, "model"),
    "sat_224":      ("dinov3_vitl16_sat", 224, "model"),
    "sat_448":      ("dinov3_vitl16_sat", 448, "model"),
    "sat_224_in":   ("dinov3_vitl16_sat", 224, "imagenet"),
    "sat_224_fmow": ("dinov3_vitl16_sat", 224, "fmow"),
    "satlas_256":   ("satlas_swinv2b", 256, "model"),
    "satlas_512":   ("satlas_swinv2b", 512, "model"),
}
SUBSETS = {"train": 3000, "id_val": 1000, "test": 1000}

def main():
    cfg = sys.argv[1]
    dev = sys.argv[2] if len(sys.argv) > 2 else "mps"
    name, size, norm = CFGS[cfg]
    spec = backbone_spec(name)
    mean, std = {"model": (spec["mean"], spec["std"]), "imagenet": IMNET, "fmow": FMOW}[norm]
    tf = build_transform(mean, std, train=False, input_size=size)
    root = Path.home() / "data/fmow/compact"
    meta = load_metadata(root)
    bb = create_backbone(name, pretrained=True).eval()
    is_vit = name.startswith("dinov3")
    if is_vit and size != 224:
        bb.set_input_size(img_size=size)
    bb = bb.to(dev)
    bs = 16 if size > 300 else 32
    out, info = {}, dict(cfg=cfg, backbone=name, size=size, norm=norm, mean=mean, std=std, device=dev)
    t_all = time.time(); n_all = 0; checked = False
    for split, n in SUBSETS.items():
        keep = stratified_subset(meta[meta.split == split], n, 0)
        ds = FMoWDataset(root, split, tf, indices=keep, meta=meta)
        R, Y, I = {}, [], []
        with torch.no_grad():
            for i in range(0, len(ds), bs):
                items = [ds[j] for j in range(i, min(i + bs, len(ds)))]
                X = torch.stack([t[0] for t in items]).to(dev)
                if is_vit:
                    tok = bb.forward_features(X)                 # after final norm
                    rd = dict(cls=tok[:, 0], patchmean=tok[:, bb.num_prefix_tokens:].mean(1))
                    if not checked:
                        assert tok.shape[1] == bb.num_prefix_tokens + (size // 16) ** 2, tok.shape
                        ref = bb(X); assert torch.allclose(rd["patchmean"], ref, atol=1e-4); checked = True
                        info["num_prefix_tokens"] = bb.num_prefix_tokens; info["tokens"] = tok.shape[1]
                else:
                    h = bb.features(X)                           # (B, H, W, 1024) stage-4, channels-last
                    rd = dict(avg_norm=bb.flatten(bb.avgpool(bb.permute(bb.norm(h)))),
                              max_nonorm=h.amax((1, 2)), avg_nonorm=h.mean((1, 2)))
                    if not checked:
                        assert torch.allclose(rd["avg_norm"], bb(X), atol=1e-4); checked = True
                        info["stage4_grid"] = list(h.shape[1:3])
                for k, v in rd.items():
                    R.setdefault(k, []).append(v.float().cpu())
                Y += [t[1] for t in items]; I += [t[2] for t in items]
        if dev == "mps":
            torch.mps.synchronize()
        for k, v in R.items():
            out[f"{split}__{k}"] = torch.cat(v).numpy()
        out[f"{split}__y"] = np.array(Y); out[f"{split}__idx"] = np.array(I)
        n_all += len(ds)
        print(cfg, split, len(ds), f"{time.time() - t_all:.0f}s", flush=True)
    info["seconds"] = round(time.time() - t_all, 1); info["n_images"] = n_all
    info["ms_per_image"] = round(1000 * info["seconds"] / n_all, 1)
    d = Path(__file__).parent / "feats"
    np.savez(d / f"{cfg}.npz", **out)
    (d / f"{cfg}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)

if __name__ == "__main__":
    main()
