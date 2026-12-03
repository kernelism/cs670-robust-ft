"""Linear probe: multinomial L2 logistic regression (sklearn L-BFGS) on cached frozen features.

C is swept on id_val (coarse decades, then the half-decade neighbours of the best).
Features are standardised for the solver; the scaler is folded back into the head so the
saved weight/bias act on raw pooled features and load straight into `Classifier.head`.

  python -m rft.linear_probe --backbone dinov2_vitb14 [--train_subset 20000]
writes outputs/<run>/{head.pt, lp_sweep.json, run.json, preds_<split>.parquet} for all 5 splits.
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
from .features import load_features
from .models import head_hash, save_head
from .utils import resolve_data_dir, write_json

DEFAULT_CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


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
    a = ap.parse_args(argv)

    fdir = Path(a.features_dir or f"features/{a.backbone}")
    num_classes = a.num_classes
    if num_classes is None:
        num_classes = len(json.loads((resolve_data_dir(a.data_dir) / "classes.json").read_text()))
    run = a.run or f"lp_{a.backbone}" + (f"_n{a.train_subset}" if a.train_subset else "")
    run_dir = Path(a.out_dir) / run

    Xtr, itr, ytr = load_features(fdir, "train")
    if a.train_subset:
        keep = stratified_subset(pd.DataFrame({"idx": itr, "y": ytr}), a.train_subset, a.subset_seed)
        mask = np.isin(itr, keep)
        Xtr, itr, ytr = Xtr[mask], itr[mask], ytr[mask]
    Xv, _, yv = load_features(fdir, "id_val")
    print(f"LP {a.backbone}: train {Xtr.shape}, id_val {Xv.shape}, classes {num_classes}", flush=True)
    res = fit_linear_probe(Xtr, ytr, Xv, yv, num_classes, a.Cs, a.max_iter, feat_norm=a.feat_norm,
                           refine=not a.no_refine, verbose=True)
    print(f"best C={res['best_C']:.3g}", flush=True)
    save_head(run_dir / "head.pt", res["weight"], res["bias"], backbone=a.backbone, feat_norm=a.feat_norm,
              extra=dict(C=res["best_C"]))
    write_json(res["sweep"], run_dir / "lp_sweep.json")
    for split in SPLITS:
        X, idx, y = load_features(fdir, split)
        X = _l2norm(X) if a.feat_norm else X
        logits = head_logits(X, res["weight"], res["bias"])
        write_preds(run_dir, split, idx, y, logits)
        print(f"  {split}: acc={(logits.argmax(1) == y).mean():.4f} (n={len(y)})", flush=True)
    write_json(dict(method="lp", backbone=a.backbone, C=res["best_C"], train_subset=a.train_subset,
                    head_hash=head_hash(run_dir / "head.pt"),
                    subset_seed=a.subset_seed, seed=0, feat_norm=a.feat_norm, n_train=int(len(ytr))),
               run_dir / "run.json")
    return run_dir


if __name__ == "__main__":
    main()
