"""Linear probe: multinomial L2 logistic regression on cached frozen features (sklearn by default).

C is swept on id_val (coarse decades, then the half-decade neighbours of the best).
Features are standardised for the solver; the scaler is folded back into the head so the
saved weight/bias act on raw pooled features and load straight into `Classifier.head`.

  python -m rft.linear_probe --backbone dinov2_vitb14 [--train_subset 20000]
writes outputs/<run>/{head.pt, lp_sweep.json, run.json, preds_<split>.parquet} for all 5 splits.

--solver lbfgs (also `lp_solver: lbfgs` in --config; the default, and the only solver allowed, for the
matched-recipe backbones in LBFGS_ONLY_BACKBONES):
Parthav's CLIP linear probe (clip_fmow.train_linear_head). Torch L-BFGS (lr 1, history 20, strong-Wolfe
line search, one step of up to 300 iterations) on L2-normalised features, full batch, zero-initialised
weight and bias, loss = mean cross-entropy + wd * ||W||^2 (bias unpenalised), wd in {0, 1e-7, 1e-6, 1e-5,
1e-4} picked on id_val accuracy (ties -> the earlier wd in the grid). The head is saved with feat_norm=True.

--input_size N: the probe of features extracted with `rft.features --input_size N` (same recipe). Part of the run
identity: default features_dir features/<backbone>_rN and run lp_<backbone>_rN; the features' input_size.json must
match; run.json records input_size. An N equal to the backbone's own size is no override.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import SPLITS, stratified_subset
from .evaluate import write_preds
from .features import check_size_marker, input_size_override, load_features, size_suffix
from .models import head_hash, save_head
from .utils import get_device, load_yaml, resolve_data_dir, write_json

DEFAULT_CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
LBFGS_WDS = [0.0, 1e-7, 1e-6, 1e-5, 1e-4]   # Parthav's grid
LBFGS_ITERS = 300
SOLVERS = ("sklearn", "lbfgs")
# Backbones on the matched recipe: L-BFGS is their default and the only solver allowed.
LBFGS_ONLY_BACKBONES = ("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m",
                        "clip_vitl14", "skyclip_vitl14", "remoteclip_vitl14")


def head_logits(X, W, b):
    return np.asarray(X, dtype=np.float32) @ W.T + b


def _l2norm(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def _fold(sk: LogisticRegression, scaler: StandardScaler, num_classes: int, d: int):
    """Head on raw features: W = coef / sigma, b = intercept - W @ mu. Classes absent from
    training get a zero row with a very negative bias, so they are never predicted."""
    coef, intercept = sk.coef_, sk.intercept_
    if coef.shape[0] == 1 and len(sk.classes_) == 2:  # binary sklearn parameterisation
        coef = np.vstack([-coef / 2, coef / 2])
        intercept = np.array([-intercept[0] / 2, intercept[0] / 2])
    W = np.zeros((num_classes, d), dtype=np.float64)
    b = np.full(num_classes, -1e4, dtype=np.float64)
    Wc = coef / scaler.scale_[None, :]
    W[sk.classes_] = Wc
    b[sk.classes_] = intercept - Wc @ scaler.mean_
    return W.astype(np.float32), b.astype(np.float32)


def fit_linear_probe(Xtr, ytr, Xval, yval, num_classes, Cs=None, max_iter=1000, tol=1e-4,
                     feat_norm=False, refine=True, verbose=False):
    Cs = sorted(Cs or DEFAULT_CS)
    if feat_norm:
        Xtr, Xval = _l2norm(Xtr), _l2norm(Xval)
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zval = scaler.transform(Xtr), scaler.transform(Xval)
    results, models = [], {}

    def run(C):
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            sk = LogisticRegression(C=C, max_iter=max_iter, tol=tol).fit(Ztr, ytr)
        acc = float((sk.predict(Zval) == yval).mean())
        r = dict(C=float(C), val_acc=acc, train_acc=float((sk.predict(Ztr) == ytr).mean()),
                 n_iter=int(np.max(sk.n_iter_)), seconds=round(time.time() - t, 1))
        if verbose:
            print(f"  C={C:.0e} val_acc={acc:.4f} iters={r['n_iter']} ({r['seconds']}s)", flush=True)
        results.append(r)
        models[float(C)] = sk

    for C in Cs:
        run(C)
    if refine and len(Cs) > 1:
        best = max(results, key=lambda r: r["val_acc"])["C"]
        for C in (best / np.sqrt(10), best * np.sqrt(10)):
            if min(Cs) <= C <= max(Cs) and all(abs(np.log10(C / r["C"])) > 1e-6 for r in results):
                run(C)
    best = max(results, key=lambda r: (r["val_acc"], -r["C"]))  # ties -> stronger regularisation
    sk = models[best["C"]]
    W, b = _fold(sk, scaler, num_classes, Xtr.shape[1])
    return dict(best_C=best["C"], sweep=sorted(results, key=lambda r: r["C"]), sklearn=sk, scaler=scaler,
                weight=W, bias=b)


def fit_linear_probe_lbfgs(Xtr, ytr, Xval, yval, num_classes, wds=None, max_iter=LBFGS_ITERS, device=None,
                           verbose=False):
    """Parthav's L-BFGS probe on L2-normalised features (see the module docstring). Returns the head acting
    on L2-normalised features (save it with feat_norm=True)."""
    import torch
    import torch.nn.functional as F

    wds = [float(w) for w in (LBFGS_WDS if wds is None else wds)]
    device = torch.device(device) if device is not None else torch.device("cpu")
    Ztr = torch.from_numpy(_l2norm(Xtr)).to(device)
    Zval = torch.from_numpy(_l2norm(Xval)).to(device)
    ttr = torch.as_tensor(np.asarray(ytr), dtype=torch.long, device=device)
    tval = torch.as_tensor(np.asarray(yval), dtype=torch.long, device=device)
    results, best = [], None
    for wd in wds:
        t = time.time()
        W = torch.zeros(num_classes, Ztr.shape[1], device=device, requires_grad=True)
        b = torch.zeros(num_classes, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=int(max_iter), history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Ztr @ W.T + b, ttr) + wd * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            loss = float(F.cross_entropy(Ztr @ W.T + b, ttr) + wd * (W ** 2).sum())
            acc = float(((Zval @ W.T + b).argmax(1) == tval).float().mean())
            tr_acc = float(((Ztr @ W.T + b).argmax(1) == ttr).float().mean())
        r = dict(wd=wd, val_acc=acc, train_acc=tr_acc, loss=loss, n_iter=int(opt.state[W].get("n_iter", 0)),
                 seconds=round(time.time() - t, 1))
        if verbose:
            print(f"  LP wd={wd:g} id_val acc={acc:.4f} train acc={tr_acc:.4f} iters={r['n_iter']} "
                  f"({r['seconds']}s)", flush=True)
        results.append(r)
        if best is None or acc > best[0]:   # strictly better replaces: ties keep the earlier wd
            best = (acc, wd, W.detach().cpu().numpy().copy(), b.detach().cpu().numpy().copy())
    _, wd, Wb, bb = best
    return dict(best_wd=wd, sweep=results, weight=Wb.astype(np.float32), bias=bb.astype(np.float32))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--features_dir", help="default features/<backbone>")
    ap.add_argument("--data_dir", help="for classes.json")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--run", help="default lp_<backbone>[_n<subset>]")
    ap.add_argument("--train_subset", type=int)
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--Cs", type=float, nargs="+", default=DEFAULT_CS)
    ap.add_argument("--no_refine", action="store_true")
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--feat_norm", action="store_true", help="L2-normalise features first (zero-shot style heads)")
    ap.add_argument("--num_classes", type=int)
    ap.add_argument("--config", help="finetune YAML; its lp_solver (if any) is the default --solver")
    ap.add_argument("--solver", choices=SOLVERS,
                    help="sklearn (default for old backbones) or lbfgs (Parthav's; implies --feat_norm; default and "
                         "required for the matched-recipe backbones)")
    ap.add_argument("--wds", type=float, nargs="+", default=LBFGS_WDS, help="lbfgs: weight-decay grid")
    ap.add_argument("--lbfgs_iters", type=int, default=LBFGS_ITERS)
    ap.add_argument("--device", help="lbfgs: torch device (default cuda > mps > cpu)")
    ap.add_argument("--input_size", type=int, help="features extracted with rft.features --input_size (run _r<N>)")
    a = ap.parse_args(argv)
    matched = a.backbone in LBFGS_ONLY_BACKBONES
    solver = a.solver or load_yaml(a.config).get("lp_solver") or ("lbfgs" if matched else "sklearn")
    if solver not in SOLVERS:
        raise SystemExit(f"unknown lp_solver {solver!r}; expected one of {SOLVERS}")
    if matched and solver != "lbfgs":
        raise SystemExit(f"{a.backbone} uses the matched recipe: its linear probe must be --solver lbfgs, "
                         f"not {solver!r}")
    feat_norm = True if solver == "lbfgs" else a.feat_norm

    size = input_size_override(a.backbone, a.input_size)
    name = a.backbone + size_suffix(size)
    fdir = Path(a.features_dir or f"features/{name}")
    check_size_marker(fdir, a.backbone, size)
    num_classes = a.num_classes
    if num_classes is None:
        num_classes = len(json.loads((resolve_data_dir(a.data_dir) / "classes.json").read_text()))
    run = a.run or f"lp_{name}" + (f"_n{a.train_subset}" if a.train_subset else "")
    run_dir = Path(a.out_dir) / run

    Xtr, itr, ytr = load_features(fdir, "train")
    if a.train_subset:
        keep = stratified_subset(pd.DataFrame({"idx": itr, "y": ytr}), a.train_subset, a.subset_seed)
        mask = np.isin(itr, keep)
        Xtr, itr, ytr = Xtr[mask], itr[mask], ytr[mask]
    Xv, _, yv = load_features(fdir, "id_val")
    print(f"LP {a.backbone} ({solver}): train {Xtr.shape}, id_val {Xv.shape}, classes {num_classes}", flush=True)
    if solver == "lbfgs":
        device = get_device(a.device)
        res = fit_linear_probe_lbfgs(Xtr, ytr, Xv, yv, num_classes, a.wds, a.lbfgs_iters, device=device,
                                     verbose=True)
        print(f"best wd={res['best_wd']:g}", flush=True)
        reg = dict(C=None, wd=res["best_wd"], wds=[float(w) for w in a.wds], lbfgs_iters=a.lbfgs_iters)
        extra = dict(solver="lbfgs", wd=res["best_wd"])
    else:
        res = fit_linear_probe(Xtr, ytr, Xv, yv, num_classes, a.Cs, a.max_iter, feat_norm=feat_norm,
                               refine=not a.no_refine, verbose=True)
        print(f"best C={res['best_C']:.3g}", flush=True)
        reg = dict(C=res["best_C"])
        extra = dict(C=res["best_C"], solver="sklearn")
    save_head(run_dir / "head.pt", res["weight"], res["bias"], backbone=a.backbone, feat_norm=feat_norm,
              extra=extra)
    write_json(res["sweep"], run_dir / "lp_sweep.json")
    for split in SPLITS:
        X, idx, y = load_features(fdir, split)
        X = _l2norm(X) if feat_norm else X
        logits = head_logits(X, res["weight"], res["bias"])
        write_preds(run_dir, split, idx, y, logits)
        print(f"  {split}: acc={(logits.argmax(1) == y).mean():.4f} (n={len(y)})", flush=True)
    write_json(dict(method="lp", backbone=a.backbone, solver=solver, **reg, train_subset=a.train_subset,
                    head_hash=head_hash(run_dir / "head.pt"),
                    subset_seed=a.subset_seed, seed=0, feat_norm=feat_norm, n_train=int(len(ytr)),
                    **(dict(input_size=size) if size is not None else {})),
               run_dir / "run.json")
    return run_dir


if __name__ == "__main__":
    main()
