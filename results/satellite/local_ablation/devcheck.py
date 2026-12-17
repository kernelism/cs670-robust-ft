"""MPS fp32 vs CPU fp32 on 8 images, 448 path included (set_input_size), plus satlas 512."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/Users/arjuns/Documents/670/project/code")
torch.set_num_threads(4)
from pathlib import Path
from rft.data import FMoWDataset, load_metadata, build_transform
from rft.models import create_backbone, backbone_spec
root = Path.home()/"data/fmow/compact"; meta = load_metadata(root)
pick = meta[meta.split=="id_val"].idx.to_numpy()[:8]
for name, size in [("dinov3_vitl16_sat", 448), ("satlas_swinv2b", 512)]:
    s = backbone_spec(name)
    ds = FMoWDataset(root, "id_val", build_transform(s["mean"], s["std"], False, size), indices=pick, meta=meta)
    X = torch.stack([ds[i][0] for i in range(8)])
    bb = create_backbone(name).eval()
    if name.startswith("dinov3"): bb.set_input_size(img_size=size)
    with torch.no_grad():
        c = bb(X); m = bb.to("mps")(X.to("mps")).cpu()
    print(name, size, X.shape, "cos min", float(F.cosine_similarity(c, m).min()),
          "rel err max", float(((c-m).norm(dim=1)/c.norm(dim=1)).max()), flush=True)
    del bb; torch.mps.empty_cache()
