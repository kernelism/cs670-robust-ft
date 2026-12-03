#!/usr/bin/env python
"""Build the compact FMoW-WILDS v1.1 copy described in PLAN.md ("Data contract").

Input:  the official WILDS v1.1 tarball (fmow_v1.1.tar.gz, ~54 GB), never extracted.
Output: <out>/metadata.parquet, <out>/images/<split>.zip (ZIP_STORED, <idx>.jpg),
        <out>/classes.json. README.md is written separately from the verify stats.

Stages (run all with no stage flag, or pick one):
  --stage meta     stream the tar once, pull rgb_metadata.csv + country_code_mapping.csv
  --stage convert  stream the tar again, convert only official-split PNGs to JPEG
  --stage verify   counts, zip<->metadata coverage, decode check, region/year tables

Split logic is a vectorised copy of wilds/datasets/fmow_dataset.py (split_scheme
'official' == 'time_after_2016'); `--stage verify` cross-checks it against the
installed `wilds` package when it is importable.

Run with an isolated env, e.g.
  ~/data/fmow/.venv/bin/python -I scripts/prepare_fmow.py \
      --tar ~/data/fmow/raw/fmow_v1.1.tar.gz --out ~/data/fmow/compact

Single streaming pass straight from the URL (Colab: no 54 GB tarball on disk). The csvs sit at
the *end* of the tar, so the split list comes from the committed metadata file
(scripts/fmow_v1.1_metadata.parquet, a copy of the verified metadata.parquet); the csvs are
captured when the stream reaches them and the splits are rebuilt from them and compared row by
row before anything is written:
  python scripts/prepare_fmow.py --tar URL --metadata scripts/fmow_v1.1_metadata.parquet \
      --out /content/fmow/compact --meta_dir /content/fmow/meta --skip_wilds_check
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

FMOW_URL = ("https://huggingface.co/datasets/pangwei/wilds-fmow/resolve/"
            "401e7c233898df2005ad4c680720407912f30854/fmow_v1.1.tar.gz")
SPLITS = ["train", "id_val", "id_test", "val", "test"]
EXPECTED = {"train": 76_863, "id_val": 11_483, "id_test": 11_327, "val": 19_915, "test": 22_108}
SIZE = (224, 224)
JPEG_QUALITY = 95
JPEG_SUBSAMPLING = 0  # 4:4:4 (no chroma subsampling); see README for the measured error
META_FILES = ("rgb_metadata.csv", "country_code_mapping.csv")
IMG_RE = re.compile(r"(?:^|/)images/rgb_img_(\d+)\.png$")

# Label order copied verbatim from wilds/datasets/fmow_dataset.py (`categories`).
CATEGORIES = ["airport", "airport_hangar", "airport_terminal", "amusement_park", "aquaculture", "archaeological_site", "barn", "border_checkpoint", "burial_site", "car_dealership", "construction_site", "crop_field", "dam", "debris_or_rubble", "educational_institution", "electric_substation", "factory_or_powerplant", "fire_station", "flooded_road", "fountain", "gas_station", "golf_course", "ground_transportation_station", "helipad", "hospital", "impoverished_settlement", "interchange", "lake_or_pond", "lighthouse", "military_facility", "multi-unit_residential", "nuclear_powerplant", "office_building", "oil_or_gas_facility", "park", "parking_lot_or_garage", "place_of_worship", "police_station", "port", "prison", "race_track", "railway_bridge", "recreational_facility", "road_bridge", "runway", "shipyard", "shopping_mall", "single-unit_residential", "smokestack", "solar_farm", "space_facility", "stadium", "storage_tank", "surface_mine", "swimming_pool", "toll_booth", "tower", "tunnel_opening", "waste_disposal", "water_treatment_facility", "wind_farm", "zoo"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------ streams
class HTTPStream(io.RawIOBase):
    """Read-only byte stream over HTTP(S) that reconnects with a Range request after a network
    error, so a dropped connection does not restart a 54 GB pass."""

    def __init__(self, url: str, retries: int = 50):
        self.url, self.retries, self.pos, self.resp, self.total = url, retries, 0, None, None
        self._open()

    def _open(self):
        import urllib.request
        req = urllib.request.Request(self.url, headers={"User-Agent": "prepare_fmow"})
        if self.pos:
            req.add_header("Range", f"bytes={self.pos}-")
        self.resp = urllib.request.urlopen(req, timeout=60)
        if self.pos and self.resp.status != 206:
            raise IOError(f"server ignored Range request (status {self.resp.status})")
        length = self.resp.headers.get("Content-Length")
        if self.total is None and length is not None:
            self.total = self.pos + int(length)

    def readable(self):
        return True

    def readinto(self, b):
        for attempt in range(self.retries):
            try:
                n = self.resp.readinto(b)
                if n == 0 and len(b) and self.total is not None and self.pos < self.total:
                    raise IOError(f"connection closed early ({self.pos:,}/{self.total:,} bytes)")
                self.pos += n
                return n
            except Exception as e:  # network hiccup: reconnect where we stopped
                log(f"stream error at byte {self.pos:,} ({e}); reconnect {attempt + 1}/{self.retries}")
                time.sleep(min(60, 2 ** attempt))
                try:
                    self._open()
                except Exception as e2:
                    log(f"reconnect failed: {e2}")
        raise IOError(f"giving up on {self.url} at byte {self.pos:,}")


def open_tar_stream(src):
    src = str(src)
    if src.startswith(("http://", "https://")):
        return tarfile.open(fileobj=io.BufferedReader(HTTPStream(src), buffer_size=1 << 22), mode="r|gz")
    return tarfile.open(Path(src).expanduser(), "r|gz")


# --------------------------------------------------------------------------- meta
def stage_meta(tar_path: Path, meta_dir: Path) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    if all((meta_dir / f).exists() for f in META_FILES):
        log(f"metadata already in {meta_dir}, skipping pass 1")
        return
    t0 = time.time()
    found = set()
    with open_tar_stream(tar_path) as tf:
        for m in tf:
            name = os.path.basename(m.name)
            if m.isfile() and name in META_FILES and "/" not in m.name.lstrip("./"):
                (meta_dir / name).write_bytes(tf.extractfile(m).read())
                found.add(name)
                log(f"extracted {name} ({m.size} bytes)")
    missing = set(META_FILES) - found
    if missing:
        sys.exit(f"metadata files missing from tar: {missing}")
    log(f"pass 1 done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------- splits
def build_metadata(meta_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Return (rows of the 5 official splits, region id -> name list), WILDS semantics."""
    md = pd.read_csv(meta_dir / "rgb_metadata.csv")
    cc = pd.read_csv(meta_dir / "country_code_mapping.csv")
    c2r = dict(zip(cc["alpha-3"], cc["region"]))
    region_name = np.array([c2r.get(c, "Other") for c in md["country_code"].tolist()], dtype=object)

    # Timestamps mix "...:56Z" and "...:56.643Z"; pandas>=2 needs format="ISO8601" for that,
    # pandas 1.x (what WILDS was written against) parses it with no format argument.
    try:
        ts = pd.to_datetime(md["timestamp"], format="ISO8601")
    except ValueError:
        ts = pd.to_datetime(md["timestamp"])
    test_ood = np.asarray(ts >= pd.Timestamp("2016-01-01", tz="UTC"))
    val_ood = np.asarray(ts >= pd.Timestamp("2013-01-01", tz="UTC")) & ~test_ood
    ood = test_ood | val_ood
    raw = md["split"].to_numpy()
    split = np.full(len(md), "", dtype=object)
    split[~ood & (raw == "train")] = "train"
    split[~ood & (raw == "val")] = "id_val"
    split[~ood & (raw == "test")] = "id_test"
    split[val_ood & (raw == "val")] = "val"
    split[test_ood & (raw == "test")] = "test"

    # WILDS region ids: order of first appearance over the *full* csv (seq rows included).
    regions = list(pd.unique(region_name))
    r2i = {r: i for i, r in enumerate(regions)}

    df = pd.DataFrame({
        "idx": np.arange(len(md), dtype=np.int64),
        "split": split,
        "y": np.array([CATEGORIES.index(c) for c in md["category"]], dtype=np.int64),
        "category": md["category"].astype(str),
        "region": np.array([r2i[r] for r in region_name], dtype=np.int64),
        "region_name": region_name.astype(str),
        "year": ts.dt.year.to_numpy().astype(np.int64),
    })
    df = df[df["split"] != ""].copy()
    df["split"] = pd.Categorical(df["split"], categories=SPLITS)
    df = df.sort_values(["split", "idx"]).reset_index(drop=True)
    df["split"] = df["split"].astype(str)
    return df, regions


# ------------------------------------------------------------------------ convert
def _convert(idx: int, png: bytes) -> tuple[int, bytes | None, str, float]:
    """PNG bytes -> (idx, jpeg bytes, source mode, mean abs diff vs RGB source)."""
    im = Image.open(io.BytesIO(png))
    mode = im.mode
    if im.size != SIZE:
        return idx, None, f"size {im.size}", -1.0
    rgb = im.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)
    jpg = buf.getvalue()
    back = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype=np.int16)
    mad = float(np.abs(back - np.asarray(rgb, dtype=np.int16)).mean())
    return idx, jpg, mode, mad


def _regions_from(df: pd.DataFrame) -> list[str]:
    r = df.drop_duplicates("region").sort_values("region")
    assert (r["region"].to_numpy() == np.arange(len(r))).all(), "region ids must be 0..R-1"
    return r["region_name"].tolist()


def check_against_csvs(df: pd.DataFrame, meta_dir: Path) -> None:
    """The committed split list must equal the one rebuilt from the tar's own csvs."""
    ref, _ = build_metadata(meta_dir)
    cols = ["idx", "split", "y", "category", "region", "region_name", "year"]
    a = df[cols].sort_values("idx").reset_index(drop=True)
    b = ref[cols].sort_values("idx").reset_index(drop=True)
    if len(a) != len(b) or not all((a[c].astype(str).values == b[c].astype(str).values).all() for c in cols):
        sys.exit("STOP: committed metadata differs from the splits rebuilt from rgb_metadata.csv")
    log(f"committed metadata == splits rebuilt from the tar's csvs ({len(a)} rows)")


def stage_convert(tar_path, out: Path, meta_dir: Path, workers: int, metadata: Path | None = None) -> None:
    if metadata:
        df = pd.read_parquet(metadata)
        regions = _regions_from(df)
        meta_dir.mkdir(parents=True, exist_ok=True)
        log(f"split list from {metadata}; capturing {META_FILES} from the stream for the cross-check")
    else:
        df, regions = build_metadata(meta_dir)
    want = dict(zip(df["idx"].tolist(), df["split"].tolist()))
    log(f"{len(want)} images wanted across {len(SPLITS)} splits")

    (out / "images").mkdir(parents=True, exist_ok=True)
    tmp = {s: out / "images" / f"{s}.zip.partial" for s in SPLITS}
    zips = {s: zipfile.ZipFile(tmp[s], "w", compression=zipfile.ZIP_STORED) for s in SPLITS}
    done: set[int] = set()
    mads: list[tuple[int, float]] = []
    modes: dict[str, int] = {}
    t0 = time.time()
    seen = 0

    def collect(futs):
        for f in futs:
            idx, jpg, mode, mad = f.result()
            if jpg is None:
                for z in zips.values():
                    z.close()
                sys.exit(f"STOP: image {idx} is not 224x224 ({mode}); refusing to resize")
            zips[want[idx]].writestr(zipfile.ZipInfo(f"{idx}.jpg", date_time=(2021, 2, 26, 0, 0, 0)), jpg)
            done.add(idx)
            mads.append((idx, mad))
            modes[mode] = modes.get(mode, 0) + 1

    with ProcessPoolExecutor(max_workers=workers) as ex, open_tar_stream(tar_path) as tf:
        pending = set()
        for m in tf:
            seen += 1
            base = os.path.basename(m.name)
            if metadata and m.isfile() and base in META_FILES and "/" not in m.name.lstrip("./"):
                (meta_dir / base).write_bytes(tf.extractfile(m).read())
                log(f"captured {base} ({m.size} bytes)")
                continue
            mm = IMG_RE.search(m.name)
            if not (m.isfile() and mm):
                continue
            idx = int(mm.group(1))
            if idx not in want or idx in done:
                continue
            pending.add(ex.submit(_convert, idx, tf.extractfile(m).read()))
            if len(pending) >= workers * 32:
                fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                collect(fin)
            if seen % 20000 == 0:
                log(f"tar members {seen}, converted {len(done)}/{len(want)}, {time.time() - t0:.0f}s")
        collect(pending)

    for z in zips.values():
        z.close()
    if metadata:
        if not all((meta_dir / f).exists() for f in META_FILES):
            sys.exit(f"STOP: {META_FILES} not found in the stream; cannot cross-check the split list")
        check_against_csvs(df, meta_dir)
    missing = set(want) - done
    if missing:
        sys.exit(f"{len(missing)} wanted images not found in tar, e.g. {sorted(missing)[:10]}; "
                 f"partial zips left in {out / 'images'}")
    for s in SPLITS:
        tmp[s].rename(out / "images" / f"{s}.zip")
    df.to_parquet(out / "metadata.parquet", index=False)
    (out / "classes.json").write_text(json.dumps(CATEGORIES, indent=1) + "\n")
    stats = {
        "source_modes": modes,
        "jpeg_mad_mean": float(np.mean([m for _, m in mads])),
        "jpeg_mad_median": float(np.median([m for _, m in mads])),
        "jpeg_mad_p99": float(np.percentile([m for _, m in mads], 99)),
        "jpeg_mad_max": float(np.max([m for _, m in mads])),
        "convert_seconds": round(time.time() - t0),
        "regions": regions,
    }
    (meta_dir / "convert_stats.json").write_text(json.dumps(stats, indent=1))
    log(f"pass 2 done: {len(done)} images in {stats['convert_seconds']}s; {stats}")


# ------------------------------------------------------------------------- verify
def wilds_split_check(meta_dir: Path, df: pd.DataFrame, regions: list[str]) -> str:
    """Run WILDS's own FMoWDataset over the csvs and compare split/region/year/y per idx."""
    try:
        from wilds.datasets.fmow_dataset import FMoWDataset
    except Exception as e:  # pragma: no cover
        return f"skipped (wilds not importable: {e})"
    import shutil
    import tempfile
    root = Path(tempfile.mkdtemp())
    d = root / "fmow_v1.1"
    d.mkdir()
    for f in META_FILES:
        shutil.copy(meta_dir / f, d / f)
    (d / "RELEASE_v1.1.txt").write_text("")
    ds = FMoWDataset(version="1.1", root_dir=str(root), download=False)
    inv = {v: k for k, v in ds._split_dict.items()}
    ref = pd.DataFrame({
        "idx": ds.full_idxs,
        "split": [inv.get(int(s), "") for s in ds._split_array],
        "y": ds._y_array.numpy(),
        "region": ds._metadata_array[:, 0].numpy(),
        "year_idx": ds._metadata_array[:, 1].numpy(),
    })
    ref = ref[ref["split"] != ""].sort_values("idx").reset_index(drop=True)
    mine = df.sort_values("idx").reset_index(drop=True)
    shutil.rmtree(root)
    assert len(ref) == len(mine), (len(ref), len(mine))
    assert (ref["idx"].values == mine["idx"].values).all()
    assert (ref["split"].values == mine["split"].values).all()
    assert (ref["y"].values == mine["y"].values).all()
    assert (ref["region"].values == mine["region"].values).all()
    assert ds._metadata_map["region"] == regions, (ds._metadata_map["region"], regions)
    assert (ref["year_idx"].values == mine["year"].values - 2002).all()
    counts = ref["split"].value_counts().to_dict()
    return f"OK: WILDS FMoWDataset gives identical idx/split/y/region/year for all {len(ref)} rows; {counts}"


def stage_verify(out: Path, meta_dir: Path, n_decode: int = 200, wilds_check: bool = True) -> dict:
    df = pd.read_parquet(out / "metadata.parquet")
    _, regions = build_metadata(meta_dir)
    ok = True
    counts = df["split"].value_counts().reindex(SPLITS).to_dict()
    for s in SPLITS:
        flag = "OK" if counts[s] == EXPECTED[s] else "MISMATCH"
        ok &= counts[s] == EXPECTED[s]
        print(f"{s:8s} {counts[s]:7d}  expected {EXPECTED[s]:7d}  {flag}")
    print(f"total    {len(df):7d}  idx unique: {df['idx'].is_unique}")
    ok &= df["idx"].is_unique

    classes = json.loads((out / "classes.json").read_text())
    print(f"classes.json: {len(classes)} classes; matches WILDS order: {classes == CATEGORIES}; "
          f"y range {df['y'].min()}..{df['y'].max()}; y<->category consistent: "
          f"{(df['category'] == df['y'].map(lambda i: classes[i])).all()}")
    ok &= len(classes) == 62 and classes == CATEGORIES

    if wilds_check:
        try:
            res = wilds_split_check(meta_dir, df, regions)
        except AssertionError:
            raise
        except Exception as e:  # e.g. wilds installed but incompatible with pandas 2
            res = f"skipped (wilds check could not run: {type(e).__name__}: {e})"
    else:
        res = "skipped (--skip_wilds_check)"
    print("WILDS cross-check:", res)

    rng = random.Random(0)
    sizes = {}
    for s in SPLITS:
        with zipfile.ZipFile(out / "images" / f"{s}.zip") as z:
            infos = z.infolist()
            names = {i.filename for i in infos}
            expect = {f"{i}.jpg" for i in df.loc[df["split"] == s, "idx"]}
            stored = all(i.compress_type == zipfile.ZIP_STORED for i in infos)
            cover = names == expect and len(names) == len(infos)
            print(f"{s}.zip: {len(infos)} members, ZIP_STORED={stored}, matches metadata 1:1={cover}")
            ok &= stored and cover
        sizes[s] = (out / "images" / f"{s}.zip").stat().st_size

    bad = 0
    sample = df.sample(n=n_decode, random_state=0)
    opened = {s: zipfile.ZipFile(out / "images" / f"{s}.zip") for s in SPLITS}
    for idx, s in zip(sample["idx"], sample["split"]):
        im = Image.open(io.BytesIO(opened[s].read(f"{idx}.jpg")))
        im.load()
        if im.size != SIZE or im.mode != "RGB" or im.format != "JPEG":
            bad += 1
    for z in opened.values():
        z.close()
    print(f"decode check: {n_decode - bad}/{n_decode} random JPEGs are 224x224 RGB JPEG")
    ok &= bad == 0

    print("\nregion counts (region id: name)")
    rt = pd.crosstab(df["region"].astype(str) + ":" + df["region_name"], df["split"],
                     rownames=["region"], colnames=["split"]).reindex(columns=SPLITS)
    print(rt.to_string())
    print("\nyear counts")
    yt = pd.crosstab(df["year"], df["split"], colnames=["split"]).reindex(columns=SPLITS)
    print(yt.to_string())
    total = sum(sizes.values()) + sum((out / f).stat().st_size for f in ("metadata.parquet", "classes.json"))
    print(f"\nzip sizes (bytes): {sizes}; compact total {total / 1e9:.3f} GB")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return {"ok": bool(ok), "wilds": res, "sizes": sizes, "total": total}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", default=str(Path("~/data/fmow/raw/fmow_v1.1.tar.gz").expanduser()),
                    help=f"local tarball path or an http(s) URL to stream (official mirror: {FMOW_URL})")
    ap.add_argument("--metadata", type=Path,
                    help="committed split list (scripts/fmow_v1.1_metadata.parquet): single pass, no meta stage")
    ap.add_argument("--skip_wilds_check", action="store_true",
                    help="skip the optional cross-check against the wilds package (needs pandas 1.x)")
    ap.add_argument("--out", type=Path, default=Path("~/data/fmow/compact").expanduser())
    ap.add_argument("--meta_dir", type=Path, default=Path("~/data/fmow/raw/meta").expanduser())
    ap.add_argument("--stage", choices=["meta", "convert", "verify", "all"], default="all")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.stage in ("meta", "all") and not a.metadata:
        stage_meta(a.tar, a.meta_dir)
    if a.stage in ("convert", "all"):
        stage_convert(a.tar, a.out, a.meta_dir, a.workers, a.metadata)
    if a.stage in ("verify", "all"):
        sys.exit(0 if stage_verify(a.out, a.meta_dir, wilds_check=not a.skip_wilds_check)["ok"] else 1)


if __name__ == "__main__":
    main()
