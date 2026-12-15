import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rft import wilds_eval as W
from rft.evaluate import write_preds

REPO = Path(__file__).resolve().parents[1]
REAL_DATA = Path.home() / "data" / "fmow" / "compact"


def _meta():
    # idx, split, y, region id (WILDS order), year. "Other" (5) is the worst region and must be ignored.
    rows = [(1, "test", 0, 0, 2016), (2, "test", 1, 0, 2016), (3, "test", 2, 2, 2017), (4, "test", 0, 2, 2017),
            (5, "test", 1, 5, 2017), (6, "test", 3, 1, 2016), (7, "id_test", 0, 0, 2010)]
    m = pd.DataFrame(rows, columns=["idx", "split", "y", "region", "year"])
    m["region_name"] = [W.REGIONS[r] for r in m.region]
    m["category"] = "c" + m.y.astype(str)
    return m


def _preds(meta, split, pred):
    m = meta[meta.split == split]
    return pd.DataFrame({"idx": m.idx.to_numpy(), "y": m.y.to_numpy(), "pred": np.asarray(pred)})


def test_evaluate_matches_wilds_semantics_by_hand():
    meta = _meta()
    # idx 1 ok, 2 wrong (Asia 1/2); 3 ok, 4 ok (Africa 2/2); 5 wrong (Other 0/1); 6 ok (Europe 1/1)
    r = W.evaluate(_preds(meta, "test", [0, 0, 2, 0, 0, 3]), meta)
    assert r["acc_avg"] == pytest.approx(4 / 6)
    assert r["acc_region:Asia"] == pytest.approx(0.5) and r["count_region:Asia"] == 2
    assert r["acc_region:Other"] == 0.0 and r["count_region:Other"] == 1
    assert r["acc_worst_region"] == pytest.approx(0.5)  # Other (0.0) excluded
    # empty groups are reported with count 0 and acc 0, as WILDS does, and never count as worst
    assert r["count_region:Oceania"] == 0 and r["acc_region:Oceania"] == 0.0
    assert r["count_year:2005"] == 0 and r["acc_year:2005"] == 0.0
    assert r["acc_year:2016"] == pytest.approx(2 / 3) and r["acc_year:2017"] == pytest.approx(2 / 3)
    assert r["acc_worst_year"] == pytest.approx(2 / 3)
    assert set(f"acc_year:{y}" for y in range(2002, 2018)) <= set(r)
    assert set(f"acc_region:{n}" for n in W.REGIONS) <= set(r)


def test_evaluate_ignores_row_order_and_works_without_y_column():
    meta = _meta()
    p = _preds(meta, "test", [0, 0, 2, 0, 0, 3])
    a = W.evaluate(p, meta)
    b = W.evaluate(p.iloc[::-1].drop(columns="y"), meta)
    assert a == b


def test_evaluate_rejects_inconsistent_inputs():
    meta = _meta()
    p = _preds(meta, "test", [0, 0, 2, 0, 0, 3])
    with pytest.raises(ValueError, match="label"):
        W.evaluate(p.assign(y=p.y + 1), meta)
    with pytest.raises(ValueError, match="idx"):
        W.evaluate(pd.concat([p, pd.DataFrame({"idx": [999], "y": [0], "pred": [0]})]), meta)
    bad = meta.copy()
    bad.loc[0, "region_name"] = "Europe"  # region id 0 is Asia in WILDS
    with pytest.raises(ValueError, match="region"):
        W.evaluate(p, bad)


def test_native_equals_official_wilds_eval_on_synthetic(contract):
    pytest.importorskip("wilds")
    meta = pd.read_parquet(contract / "metadata.parquet")
    rng = np.random.default_rng(0)
    for split in ("id_val", "id_test", "val", "test"):
        m = meta[meta.split == split]
        pred = np.where(rng.random(len(m)) < 0.6, m.y, (m.y + 1) % 4)
        p = pd.DataFrame({"idx": m.idx, "y": m.y, "pred": pred})
        ours, ref = W.evaluate(p, meta), W.evaluate_with_wilds(p, meta)
        assert set(ours) == set(ref)
        for k in ref:
            assert ours[k] == pytest.approx(ref[k], abs=1e-6), (split, k)


def test_worst_region_name_skips_other_and_empty():
    r = {f"acc_region:{n}": v for n, v in zip(W.REGIONS, [0.5, 0.0, 0.4, 0.9, 0.0, 0.1])}
    r.update({f"count_region:{n}": c for n, c in zip(W.REGIONS, [10, 0, 5, 3, 0, 2])})
    assert W.worst_region_name(r) == "Africa"


def test_eval_run_cli_writes_json(contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    run = tmp_path / "run_a"
    for split in ("id_val", "test"):
        m = meta[meta.split == split]
        write_preds(run, split, m.idx.to_numpy(), m.y.to_numpy(), np.eye(4, dtype=np.float32)[m.y.to_numpy()])
    W.main(["--data_dir", str(contract), str(run)])
    out = json.loads((run / "wilds_eval.json").read_text())
    assert set(out) == {"id_val", "test"}
    assert out["test"]["acc_avg"] == 1.0 and out["test"]["acc_worst_region"] == 1.0


@pytest.mark.skipif(not (REAL_DATA / "metadata.parquet").exists(), reason="needs the compact FMoW metadata")
def test_reproduces_parthavs_official_crosscheck():
    """Parthav ran WILDS' FMoWDataset.eval on his CLIP predictions; we must reproduce it to 0.01 points."""
    from rft.cross_backbone import align_clip_split, split_meta
    meta = pd.read_parquet(REAL_DATA / "metadata.parquet")
    smeta = split_meta(meta)
    ref = pd.read_csv(REPO / "results" / "clip" / "results" / "crosscheck_wilds_eval.csv")
    worst = 0.0
    for (run, split), g in ref.groupby(["run", "split"]):
        pred = np.load(REPO / "results" / "clip" / "preds" / f"{run}.npz")[split]
        d = align_clip_split(pred, smeta[split])
        r = W.evaluate(d[["idx", "y", "pred"]], meta)
        for _, row in g.iterrows():
            worst = max(worst, abs(100 * r[row.metric] - 100 * row.wilds))
    assert len(ref) == 72
    assert worst < 0.01


def test_evaluate_run_refuses_a_partial_split(contract, tmp_path):
    meta = pd.read_parquet(contract / "metadata.parquet")
    m = meta[meta.split == "test"]
    run = tmp_path / "smoke"
    for part in (m.iloc[:-1], pd.concat([m, meta[meta.split == "val"].iloc[:1]])):  # missing / extra idx
        write_preds(run, "test", part.idx.to_numpy(), part.y.to_numpy(),
                    np.eye(4, dtype=np.float32)[part.y.to_numpy()])
        with pytest.raises(ValueError, match="test"):
            W.evaluate_run(run, meta)
    with pytest.raises(ValueError, match="test"):
        W.evaluate(m.iloc[:-1][["idx", "y"]].assign(pred=0), meta, split="test")
    assert W.evaluate(m[["idx", "y"]].assign(pred=0), meta, split="test")["count_region:Other"] >= 1
