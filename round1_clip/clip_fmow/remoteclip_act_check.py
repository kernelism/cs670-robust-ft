# RemoteCLIP ships an OpenCLIP state dict with no activation flag. Pick QuickGELU vs GELU by
# zero-shot ID-val accuracy (never OOD); writes ../out_remoteclip/remoteclip_arch.txt.
import os, sys, clip_fmow as C


def main():
    C.CACHE_DIR = "../out/cache"; C.WORKERS = 4; C.BACKBONE = "remoteclip"
    data = C.load_data("../out"); dev = C.get_device(); res = {}
    for arch in ["ViT-B-32-quickgelu", "ViT-B-32"]:
        C.REMOTECLIP_ARCH = arch
        m, _, tok = C.load_clip(dev); zs = C.zeroshot_head(m, tok, dev)
        p = C.predict(C.Clf(m.visual, zs), data["id_val"], dev)
        res[arch] = float((p == data["id_val"].y).mean()); print(arch, "zero-shot id_val", res[arch], flush=True)
    best = max(res, key=res.get); os.makedirs("../out_remoteclip", exist_ok=True)
    open("../out_remoteclip/remoteclip_arch.txt", "w").write(best + "\n"); print("chosen", best, flush=True)


if __name__ == "__main__":   # required on Windows: DataLoader workers re-import this file
    main()
