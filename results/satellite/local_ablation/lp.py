"""L-BFGS LP (rft.linear_probe.fit_linear_probe_lbfgs: L2-norm feats, wd grid on id_val, 300 iters) per cfg x readout."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/Users/arjuns/Documents/670/project/code")
torch.set_num_threads(4)
from pathlib import Path
from rft.linear_probe import fit_linear_probe_lbfgs, _l2norm, head_logits
d = Path(__file__).parent / "feats"
res_path = Path(__file__).parent / "lp_results.json"
res = json.loads(res_path.read_text()) if res_path.exists() else {}
for f in sorted(d.glob("*.npz")):
    z = np.load(f); cfg = f.stem
    reads = sorted({k.split("__")[1] for k in z.files if k.startswith("train__") and k not in ("train__y", "train__idx")})
    for r in reads:
        key = f"{cfg}/{r}"
        if key in res: continue
        assert (z["train__idx"] == np.load(d / "web_224.npz")["train__idx"]).all() if (d / "web_224.npz").exists() else True
        out = fit_linear_probe_lbfgs(z[f"train__{r}"], z["train__y"], z[f"id_val__{r}"], z["id_val__y"], 62, device="cpu")
        accs = {}
        for s in ("id_val", "test"):
            lg = head_logits(_l2norm(z[f"{s}__{r}"]), out["weight"], out["bias"])
            accs[s] = float((lg.argmax(1) == z[f"{s}__y"]).mean())
        res[key] = dict(best_wd=out["best_wd"], id_val=accs["id_val"], test=accs["test"],
                        sweep={str(s["wd"]): round(s["val_acc"], 4) for s in out["sweep"]})
        print(key, res[key], flush=True)
        res_path.write_text(json.dumps(res, indent=1))
