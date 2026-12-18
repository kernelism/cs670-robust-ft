#!/usr/bin/env python3
"""Parthav's results for the joint report (Arjun's report_overleaf). Writes, into <gen>/:
  rows_prithvi.tex  - Prithvi rows for tab_round2 (same columns as Arjun's make_assets.py)
  tab_rsclip.tex    - remote-sensing CLIP ViT-B/32 table (3 seeds) with a plain CLIP ViT-B/32 reference
  numbers_parthav.tex - macros used in the text
Everything is computed from per-example predictions (out*/preds/*.npz) and the shared cache metadata.
Definitions follow make_assets.py: Worst = OOD test worst region (excl. Other); Gap = next-worst region minus
Africa; Rel. gap = Gap / next-worst; SUR->PoW = share of the 680 African single-unit residential OOD test images
predicted as place of worship. Multi-seed rows are seed means of the per-seed values.
Usage (project root): python report/make_merge_assets.py [--gen report/merged/gen]"""
import argparse, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "clip_fmow"))
import clip_fmow as C
C.CACHE_DIR = os.path.join(ROOT, "out", "cache")
ap = argparse.ArgumentParser(); ap.add_argument("--gen", default=os.path.join(ROOT, "report", "merged", "gen"))
GEN = ap.parse_args().gen; os.makedirs(GEN, exist_ok=True)

SPL = ["id_val", "id_test", "val", "test"]
meta = {s: np.load(C.cache_paths(os.path.join(ROOT, "out"), s)[1], allow_pickle=True) for s in SPL}
RN = list(meta["test"]["region_names"]); CN = C.class_names()
AFR, SUR, POW = RN.index("Africa"), CN.index("single-unit residential"), CN.index("place of worship")
y, reg = meta["test"]["y"], meta["test"]["region"]
afr_sur = (y == SUR) & (reg == AFR)
assert afr_sur.sum() == 680


def preds(d, run):
    f = os.path.join(ROOT, d, "preds", run + ".npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def one(p):
    ci = p["id_test"].astype(int) == meta["id_test"]["y"]; co = p["test"].astype(int) == y
    accs = {r: co[reg == i].mean() for i, r in enumerate(RN) if r != "Other"}
    order = sorted(accs, key=accs.get)
    worst, nxt = order[0], order[1]
    gap = (accs[nxt] - accs["Africa"]) if worst == "Africa" else float("nan")
    return {"id": 100 * ci.mean(), "ood": 100 * co.mean(), "wr": 100 * accs[worst], "wname": worst,
            "gap": 100 * gap, "rel": 100 * gap / accs[nxt] if worst == "Africa" else float("nan"),
            "pow": 100 * (p["test"].astype(int)[afr_sur] == POW).mean(),
            "idval": 100 * (p["id_val"].astype(int) == meta["id_val"]["y"]).mean()}


def stats(d, fam, alpha=None, seeds=(0, 1, 2)):
    names = [fam] if fam in ("zeroshot", "linprobe") else [f"{fam}_s{s}" + (f"_a{alpha:.2f}" if alpha is not None else "") for s in seeds]
    rs = [one(p) for p in (preds(d, n) for n in names) if p is not None]
    if not rs: return None
    out = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k != "wname"}
    out["std_ood"] = float(np.std([r["ood"] for r in rs], ddof=1)) if len(rs) > 1 else None
    out["std_id"] = float(np.std([r["id"] for r in rs], ddof=1)) if len(rs) > 1 else None
    out["std_wr"] = float(np.std([r["wr"] for r in rs], ddof=1)) if len(rs) > 1 else None
    out["wname"] = rs[0]["wname"]; out["n"] = len(rs)
    return out


f1 = lambda x: f"{x:.1f}"
def pm(v, s):
    return f1(v) + (f"{{\\scriptsize$\\pm${s:.1f}}}" if s is not None else "")
def row(name, lab, r, std=False):
    wr = f1(r["wr"]) + ("" if r["wname"] == "Africa" else f" ({r['wname']})")
    gap = "--" if np.isnan(r["gap"]) else f1(r["gap"]); rel = "--" if np.isnan(r["rel"]) else f"{r['rel']:.0f}\\%"
    return (f"{name} & {lab} & {pm(r['id'], r['std_id'] if std else None)} & {pm(r['ood'], r['std_ood'] if std else None)} & "
            f"{wr} & {gap} & {rel} & {f1(r['pow'])} \\\\")

# ---------------- Prithvi (3 seeds, lr 1e-4 picked on seed-0 ID val)
P = "out_prithvi"
pr = {"lp": stats(P, "linprobe"), "ft_nrm": stats(P, "ft_rand_lr1e-04"), "ft_ls": stats(P, "ft_rand_lr1e-04_ls100"),
      "lpft": stats(P, "lpft_lr1e-04"), "wise08": stats(P, "wise_lp_lr1e-04", 0.8)}
L = [row("Prithvi-EO-2.0-100M (HLS)$^\\ddagger$", "LP", pr["lp"]),
     row("", "FT, normalised features", pr["ft_nrm"]),
     row("", "FT, logits $\\times$100", pr["ft_ls"]),
     row("", "LP-FT", pr["lpft"]),
     row("", "WiSE-FT (LP start), $\\alpha{=}$1", pr["lpft"])]
open(os.path.join(GEN, "rows_prithvi.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

# ---------------- remote-sensing CLIP ViT-B/32 (3 seeds) + plain CLIP ViT-B/32 reference (seed 0)
rs = {}
for bb, d in [("sky", "out_skyclip"), ("rem", "out_remoteclip")]:
    rs[bb] = {"zs": stats(d, "zeroshot"), "lp": stats(d, "linprobe"), "ft": stats(d, "ft_zs"), "lpft": stats(d, "lpft"),
              "wzs08": stats(d, "wise_zs", 0.8), "wlp08": stats(d, "wise_lp", 0.8)}
ref = {"lp": stats("out_clip_b32", "linprobe"), "ft": stats("out_clip_b32", "ft_zs", seeds=(0,))}
# alpha picked on ID val = argmax of seed-mean ID val over the grid (ties -> smaller alpha, as in Arjun's rule)
def pick(d, start, endpoint):
    best, bv = None, -1
    for a in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        r = stats(d, {"zs": "zeroshot", "lp": "linprobe"}[start]) if a == 0 else (stats(d, endpoint) if a == 1 else stats(d, f"wise_{start}", a))
        if r["idval"] > bv + 1e-12: best, bv = a, r["idval"]
    return best
alpha = {(bb, st): pick(d, st, ep) for bb, d in [("sky", "out_skyclip"), ("rem", "out_remoteclip")]
         for st, ep in [("zs", "ft_zs"), ("lp", "lpft")]}
def wise(bb, st):
    a = alpha[(bb, st)]; d = {"sky": "out_skyclip", "rem": "out_remoteclip"}[bb]
    return a, (stats(d, f"wise_{st}", a) if 0 < a < 1 else rs[bb]["ft" if st == "zs" else "lpft"] if a == 1 else rs[bb][st])
fa = lambda a: ("%g" % a)
T = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
     r"Backbone (pretraining) & Method & ID test & OOD avg & Worst & Gap & Rel.\ gap & SUR$\to$PoW \\", r"\midrule",
     row(r"CLIP-B/32 (web)$^\ast$", "LP", ref["lp"]), row("", "FT (zero-shot head)", ref["ft"]), r"\midrule"]
for bb, name in [("sky", "SkyCLIP-B/32 (SkyScript)"), ("rem", "RemoteCLIP-B/32 (RS data)")]:
    az, wz = wise(bb, "zs"); al, wl = wise(bb, "lp")
    T += [row(name, "Zero-shot", rs[bb]["zs"]), row("", "LP", rs[bb]["lp"]),
          row("", "FT (zero-shot head)", rs[bb]["ft"], True), row("", "LP-FT", rs[bb]["lpft"], True),
          row("", f"WiSE-FT (ZS start), $\\alpha{{=}}${fa(az)}", wz, True),
          row("", f"WiSE-FT (LP start), $\\alpha{{=}}${fa(al)}", wl, True)]
    if bb == "sky": T.append(r"\midrule")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(GEN, "tab_rsclip.tex"), "w", encoding="utf-8").write("\n".join(T) + "\n")

# ---------------- macros for the text
M = {}
def put(k, v, nd=1, sign=False):
    M[k] = (f"{v:+.{nd}f}".replace("-", "$-$") if sign else f"{v:.{nd}f}")
for k, r in pr.items():
    tag = {"lp": "LP", "ft_nrm": "FTnrm", "ft_ls": "FTls", "lpft": "LPFT", "wise08": "WiseEight"}[k]
    for m in ["id", "ood", "wr", "pow", "gap"]:
        put(f"Pr{tag}{m.capitalize()}", r[m])
put("PrWiseEightMinusLPFTOod", pr["wise08"]["ood"] - pr["lpft"]["ood"], sign=True)
put("PrLPFTMinusFTlsOod", pr["lpft"]["ood"] - pr["ft_ls"]["ood"], sign=True)
put("PrFTlsMinusNrmOod", pr["ft_ls"]["ood"] - pr["ft_nrm"]["ood"], sign=True)
put("PrFTlsMinusNrmOodU", pr["ft_ls"]["ood"] - pr["ft_nrm"]["ood"])
clipB_lpft_ood, clipB_lp_ood = 58.07400036185996, 43.24678849285327   # Round-1 CLIP-B/16 (report/main_table.csv)
put("PrBelowClipBLPFT", clipB_lpft_ood - pr["lpft"]["ood"]); put("PrBelowClipBLP", clipB_lp_ood - pr["lp"]["ood"])
for bb, B in [("sky", "Sky"), ("rem", "Rem")]:
    put(f"{B}BLPOod", rs[bb]["lp"]["ood"]); put(f"{B}BLPId", rs[bb]["lp"]["id"])
    put(f"{B}BFTOod", rs[bb]["ft"]["ood"]); put(f"{B}BFTId", rs[bb]["ft"]["id"]); put(f"{B}BFTWr", rs[bb]["ft"]["wr"])
    put(f"{B}BLPMinusRefOod", rs[bb]["lp"]["ood"] - ref["lp"]["ood"], sign=True)
    put(f"{B}BLPMinusRefId", rs[bb]["lp"]["id"] - ref["lp"]["id"], sign=True)
    put(f"{B}BFTMinusRefOod", rs[bb]["ft"]["ood"] - ref["ft"]["ood"], sign=True)
    put(f"{B}BLPFTMinusFTOod", rs[bb]["lpft"]["ood"] - rs[bb]["ft"]["ood"], sign=True)
    put(f"{B}BFTGap", rs[bb]["ft"]["gap"]); put(f"{B}BFTPow", rs[bb]["ft"]["pow"])
az, wz = wise("sky", "zs")
put("SkyBWiseZSMinusFTOod", wz["ood"] - rs["sky"]["ft"]["ood"], sign=True)
put("SkyBWiseZSMinusFTWr", wz["wr"] - rs["sky"]["ft"]["wr"], sign=True)
put("SkyBWiseZSMinusFTId", wz["id"] - rs["sky"]["ft"]["id"], sign=True)
put("SkyBWiseZSOodStd", wz["std_ood"]); put("SkyBFTOodStd", rs["sky"]["ft"]["std_ood"])
al, wl = wise("rem", "lp")
put("RemBWiseLPMinusLPFTOod", wl["ood"] - rs["rem"]["lpft"]["ood"], sign=True)
put("RemBWiseLPMinusFTOod", wl["ood"] - rs["rem"]["ft"]["ood"], sign=True)
put("RefBLPOod", ref["lp"]["ood"]); put("RefBFTOod", ref["ft"]["ood"]); put("RefBFTId", ref["ft"]["id"])
# CLIP-B/16 random head with logit scale 100 (seed 0) vs unscaled (seed 0) vs zero-shot head (seed 0)
ls = one(preds("out", "ft_rand_ls100_s0")); un = one(preds("out", "ft_rand_s0")); zh = one(preds("out", "ft_zs_s0"))
put("ClipBRandLsOod", ls["ood"]); put("ClipBRandLsId", ls["id"]); put("ClipBRandOodSeed", un["ood"]); put("ClipBZSHeadOodSeed", zh["ood"])
put("ClipBLsShare", 100 * (ls["ood"] - un["ood"]) / (zh["ood"] - un["ood"]), nd=0)
with open(os.path.join(GEN, "numbers_parthav.tex"), "w", encoding="utf-8") as f:
    f.write("% Generated by report/make_merge_assets.py from Parthav's per-example predictions.\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(os.path.join(GEN, "rows_prithvi.tex"), encoding="utf-8").read())
print(open(os.path.join(GEN, "tab_rsclip.tex"), encoding="utf-8").read())
print(alpha)
for k, v in M.items(): print(k, v)
