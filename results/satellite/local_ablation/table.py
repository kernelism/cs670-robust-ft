import json
from pathlib import Path
d = Path(__file__).parent
res = json.loads((d / "lp_results.json").read_text())
CUR = {"web_224/patchmean", "sat_224/patchmean", "satlas_256/avg_norm"}
rows = []
for k, v in res.items():
    cfg, rd = k.split("/")
    info = json.loads((d / "feats" / f"{cfg}.json").read_text())
    rows.append((info["backbone"], info["size"], info["norm"], rd, v["id_val"], v["test"], v["best_wd"], info["ms_per_image"], k in CUR))
for r in sorted(rows, key=lambda r: (r[0], -r[4])):
    print(f"{r[0]:20s} {r[1]:4d} {r[2]:9s} {r[3]:11s} id_val {100*r[4]:5.1f} OOD {100*r[5]:5.1f} wd {r[6]:g} {r[7]}ms/img {'<- current' if r[8] else ''}")
