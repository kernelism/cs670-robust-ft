"""Single-pass streaming build in scripts/prepare_fmow.py (Colab path), on a tiny fake WILDS tarball."""
import sys
import io
import tarfile
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # importable by name so worker processes can unpickle _convert
import prepare_fmow as P  # noqa: E402


def _fake_tar(path):
    """rgb_img_<i>.png images first, csvs at the end (like the real tarball)."""
    rows = [  # split, timestamp, category, country
        ("train", "2010-05-01T10:00:00Z", "airport", "USA"),
        ("val", "2011-05-01T10:00:00.5Z", "barn", "FRA"),
        ("test", "2012-05-01T10:00:00Z", "dam", "KEN"),
        ("val", "2014-05-01T10:00:00Z", "zoo", "XXX"),
        ("test", "2017-05-01T10:00:00Z", "airport", "USA"),
        ("seq", "2017-05-01T10:00:00Z", "airport", "USA"),
        ("train", "2015-05-01T10:00:00Z", "barn", "USA"),  # OOD-year train row: dropped by WILDS
    ]
    md = pd.DataFrame(rows, columns=["split", "timestamp", "category", "country_code"])
    cc = pd.DataFrame({"alpha-3": ["USA", "FRA", "KEN"], "region": ["Americas", "Europe", "Africa"]})
    with tarfile.open(path, "w:gz") as tf:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for i in range(len(md)):
            buf = io.BytesIO()
            Image.fromarray(np.full((224, 224, 3), 20 * i, np.uint8)).save(buf, format="PNG")
            add(f"fmow_v1.1/images/rgb_img_{i}.png", buf.getvalue())
        add("rgb_metadata.csv", md.to_csv(index=False).encode())
        add("country_code_mapping.csv", cc.to_csv(index=False).encode())
    return md


@pytest.fixture()
def fake(tmp_path):
    tar = tmp_path / "fmow_v1.1.tar.gz"
    _fake_tar(tar)
    # the "committed" split list = what the two-pass build would produce from the csvs
    meta_dir = tmp_path / "ref_meta"
    meta_dir.mkdir()
    with tarfile.open(tar) as tf:
        for f in P.META_FILES:
            (meta_dir / f).write_bytes(tf.extractfile(f).read())
    df, _ = P.build_metadata(meta_dir)
    committed = tmp_path / "committed.parquet"
    df.to_parquet(committed, index=False)
    return tar, committed, df


def _serve(data: bytes, drop_first_after: int | None):
    state = {"dropped": False, "ranges": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            start = 0
            rng = self.headers.get("Range")
            if rng:
                start = int(rng.split("=")[1].split("-")[0])
                state["ranges"].append(start)
                self.send_response(206)
            else:
                self.send_response(200)
            body = data[start:]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if drop_first_after and not state["dropped"]:
                state["dropped"] = True
                self.wfile.write(body[:drop_first_after])
                self.wfile.flush()
                self.connection.shutdown(2)  # connection drops mid-body
                return
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/fmow_v1.1.tar.gz", state


def test_http_stream_resumes_after_a_dropped_connection(fake):
    tar, _, _ = fake
    data = tar.read_bytes()
    cut = len(data) // 3
    srv, url, state = _serve(data, drop_first_after=cut)
    try:
        got = P.HTTPStream(url, retries=3).read()
    finally:
        srv.shutdown()
    assert got == data
    assert state["ranges"] == [cut]


def _check_output(out, df):
    meta = pd.read_parquet(out / "metadata.parquet")
    assert len(meta) == len(df) == 5
    import zipfile
    for s in meta.split.unique():
        with zipfile.ZipFile(out / "images" / f"{s}.zip") as z:
            assert sorted(z.namelist()) == sorted(f"{i}.jpg" for i in meta[meta.split == s].idx)


def test_single_pass_from_url_with_committed_metadata(fake, tmp_path):
    tar, committed, df = fake
    data = tar.read_bytes()
    srv, url, state = _serve(data, drop_first_after=len(data) // 2)
    try:
        P.stage_convert(url, tmp_path / "out", tmp_path / "meta", workers=1, metadata=committed)
    finally:
        srv.shutdown()
    _check_output(tmp_path / "out", df)
    assert (tmp_path / "meta" / "rgb_metadata.csv").exists()
    assert state["ranges"] == [len(data) // 2]  # the stream reconnected once


def test_single_pass_stops_if_committed_metadata_disagrees_with_csvs(fake, tmp_path):
    tar, committed, df = fake
    bad = df.copy()
    bad.loc[0, "y"] = (bad.loc[0, "y"] + 1) % 62
    bad.to_parquet(committed, index=False)
    with pytest.raises(SystemExit):
        P.stage_convert(tar, tmp_path / "out", tmp_path / "meta", workers=1, metadata=committed)
    assert not (tmp_path / "out" / "metadata.parquet").exists()


def test_committed_metadata_is_the_verified_contract_file():
    m = pd.read_parquet(ROOT / "scripts" / "fmow_v1.1_metadata.parquet")
    assert m.split.value_counts().to_dict() == P.EXPECTED
    assert P._regions_from(m) == ["Asia", "Europe", "Africa", "Americas", "Oceania", "Other"]
