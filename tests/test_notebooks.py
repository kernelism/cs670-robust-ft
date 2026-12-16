import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_notebooks_are_up_to_date_and_their_python_compiles(tmp_path):
    before = {n: (ROOT / "notebooks" / n).read_text() for n in ("colab.ipynb", "kaggle.ipynb")}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_notebooks.py")], check=True, capture_output=True)
    for name, text in before.items():
        assert (ROOT / "notebooks" / name).read_text() == text, f"{name} is stale; run scripts/make_notebooks.py"
        nb = json.loads(text)
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(l for l in cell["source"] if not l.lstrip().startswith(("!", "%")))
            ast.parse(src)


def _stage_cell(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text())
    return "".join(nb["cells"][-1]["source"])


def _run_stage(name, monkeypatch, fail_on=None, step_hours=0.0, **ns):
    """exec the stage cell with subprocess.run faked; each command advances a fake clock by step_hours."""
    cmds = []
    clock = [1_000_000.0]

    class R:
        returncode = 0

    class Bad:
        returncode = 1

    def fake_run(cmd, shell=True):
        cmds.append(cmd)
        clock[0] += step_hours * 3600
        return Bad() if fail_on and fail_on in cmd else R()

    import time
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(time, "time", lambda: clock[0])
    base = dict(BACKBONE="dinov2_vitb14", TRAIN_SUBSET=40000, DATA="/d", OUT="/o", CKPT="/c", FEAT="/f",
                WORK="/nonexistent-work", MAX_HOURS=None, GRID_INDEX=[0], EXTRA="", BEST_LR=None, SEEDS=[1, 2], WISE_RUN=None)
    base.update(ns)
    if "T0_AGO" in base:
        base["T0"] = clock[0] - base.pop("T0_AGO") * 3600
    exec(_stage_cell(name), base)
    return cmds


def test_seeds_stage_rejects_a_single_lr(monkeypatch):
    for name in ("colab.ipynb", "kaggle.ipynb"):
        with pytest.raises(SystemExit, match="per-method dict"):
            _run_stage(name, monkeypatch, STAGES="seeds", BEST_LR=3e-5)


def test_seeds_stage_uses_each_methods_own_lr(monkeypatch):
    cmds = _run_stage("colab.ipynb", monkeypatch, STAGES="seeds", BEST_LR={"ft": 1e-4, "lpft": 1e-5})
    assert len(cmds) == 2
    assert "--method ft --lr 0.0001" in cmds[0] and "--method lpft --lr 1e-05" in cmds[1]


NOTEBOOKS = ("colab.ipynb", "kaggle.ipynb")


def _ns(name, tmp_path):
    # kaggle reports disk use of WORK; analysis lives at OUT/../analysis
    return dict(WORK=str(tmp_path), OUT=str(tmp_path / "outputs"))


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_stages_run_in_order(name, monkeypatch, tmp_path):
    cmds = _run_stage(name, monkeypatch, STAGES=["features", "lp", "benchmark"], **_ns(name, tmp_path))
    assert len(cmds) == 3
    assert "rft.features" in cmds[0] and "rft.linear_probe" in cmds[1] and "benchmark.py" in cmds[2]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_single_string_stage_still_works(name, monkeypatch, tmp_path):
    cmds = _run_stage(name, monkeypatch, STAGES="lp", **_ns(name, tmp_path))
    assert len(cmds) == 1 and "rft.linear_probe" in cmds[0]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_stops_on_first_failure_and_prints_summary(name, monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _run_stage(name, monkeypatch, fail_on="rft.features", STAGES=["features", "lp"], **_ns(name, tmp_path))
    out = capsys.readouterr().out
    assert "summary" in out.lower()
    assert "failed" in out and "not run" in out


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_unknown_stage_is_rejected_before_anything_runs(name, monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="unknown stage"):
        _run_stage(name, monkeypatch, STAGES=["features", "lpp"], **_ns(name, tmp_path))


def test_kaggle_default_stages_and_budget():
    nb = json.loads((ROOT / "notebooks" / "kaggle.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert 'STAGES = ["features", "lp", "benchmark"]' in src
    assert "MAX_HOURS = 11" in src


def _sweep_deadline(cmd):
    head = cmd.split(" -- ")[0]          # a sweep flag, shared by every job it launches
    assert "--max_hours" not in cmd
    return float(head.split("--deadline ")[1].split()[0])


def test_max_hours_is_one_absolute_deadline_for_the_whole_commit(monkeypatch, tmp_path):
    # features takes 5 h, then ft and seeds both get the same deadline: start + 11 h
    t0 = 1_000_000.0
    cmds = _run_stage("kaggle.ipynb", monkeypatch, step_hours=5, MAX_HOURS=11, STAGES=["features", "ft", "seeds"],
                      BEST_LR={"ft": 1e-4}, **_ns("kaggle.ipynb", tmp_path))
    assert "rft.sweep" in cmds[1] and "rft.sweep" in cmds[2]
    assert _sweep_deadline(cmds[1]) == _sweep_deadline(cmds[2]) == t0 + 11 * 3600


def test_deadline_counts_time_before_the_stage_cell(monkeypatch, tmp_path):
    # data build etc. used 10.5 h since T0, so the deadline is 0.5 h away
    cmds = _run_stage("kaggle.ipynb", monkeypatch, T0_AGO=10.5, MAX_HOURS=11, STAGES=["lpft"],
                      **_ns("kaggle.ipynb", tmp_path))
    assert _sweep_deadline(cmds[0]) == 1_000_000.0 + 0.5 * 3600


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_no_deadline_without_max_hours(name, monkeypatch, tmp_path):
    cmds = _run_stage(name, monkeypatch, STAGES="ft", **_ns(name, tmp_path))
    assert "--deadline" not in cmds[0] and "--max_hours" not in cmds[0]


def test_stages_are_skipped_when_under_a_quarter_hour_is_left(monkeypatch, tmp_path, capsys):
    cmds = _run_stage("kaggle.ipynb", monkeypatch, step_hours=5.4, MAX_HOURS=11,
                      STAGES=["features", "lp", "ft"], **_ns("kaggle.ipynb", tmp_path))
    assert len(cmds) == 2
    out = capsys.readouterr().out
    assert "skipping" in out.lower() and "ft" in out
    assert "skipped" in out


def test_kaggle_reports_disk_use_and_warns_above_17gb(monkeypatch, tmp_path, capsys):
    with open(tmp_path / "big.bin", "wb") as f:   # sparse: 18 GB apparent size, no real disk use
        f.truncate(18 * 10**9)
    _run_stage("kaggle.ipynb", monkeypatch, STAGES=["lp"], **_ns("kaggle.ipynb", tmp_path))
    out = capsys.readouterr().out
    assert "18.0 GB" in out
    assert "WARNING" in out and "17 GB" in out


def test_summary_prints_runs_csv_rows(monkeypatch, tmp_path, capsys):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "runs.csv").write_text("run,id_test\nlp_dinov2_vitb14_n40000,0.5123\n")
    _run_stage("kaggle.ipynb", monkeypatch, STAGES=["lp"], **_ns("kaggle.ipynb", tmp_path))
    out = capsys.readouterr().out
    assert "lp_dinov2_vitb14_n40000" in out and "0.5123" in out
    assert "lp" in out and "ok" in out


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_wise_accepts_one_run_name_or_a_list(name, monkeypatch, tmp_path):
    for run in ("lpft_a", "lpft_b"):
        (tmp_path / "outputs" / run).mkdir(parents=True)
        (tmp_path / "outputs" / run / "run.json").write_text('{"status": "done"}')
    one = _run_stage(name, monkeypatch, STAGES="wise", WISE_RUN="lpft_a", **_ns(name, tmp_path))
    two = _run_stage(name, monkeypatch, STAGES="wise", WISE_RUN=["lpft_a", "lpft_b"], **_ns(name, tmp_path))
    assert len(one) == 1 and "--run wise_lpft_a" in one[0]
    assert len(two) == 2 and "--run wise_lpft_b" in two[1]
    with pytest.raises(SystemExit, match="WISE_RUN"):
        _run_stage(name, monkeypatch, STAGES="wise", **_ns(name, tmp_path))


# ----------------------------------------------------------------------------- satellite stages
@pytest.mark.parametrize("stages,ns,match", [
    (["satA", "satB"], {}, "SAT_ROBUST"),
    (["satB"], {"SAT_ROBUST": "best"}, "SAT_ROBUST"),
    (["satC"], {}, "AFRICA_BACKBONE"),
    (["satC"], {"AFRICA_BACKBONE": "dinov2_vitb14"}, "AFRICA_BACKBONE"),
    (["satC"], {"AFRICA_BACKBONE": "satlas_swinv2b"}, "SAT_ROBUST"),
    (["satB"], {"SAT_ROBUST": "lpft", "CLIP_FULL": ["dinov3_vitl16_sat"]}, "CLIP_FULL"),
])
def test_bad_satellite_parameters_stop_before_anything_runs(monkeypatch, tmp_path, stages, ns, match):
    with pytest.raises(SystemExit, match=match):
        _run_stage("kaggle.ipynb", monkeypatch, STAGES=["features"] + stages, DRY_RUN=True, **ns,
                   **_ns("kaggle.ipynb", tmp_path))


def test_satellite_stages_are_kaggle_only(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="unknown stage"):
        _run_stage("colab.ipynb", monkeypatch, STAGES=["satA"], **_ns("colab.ipynb", tmp_path))


def test_satellite_stage_uses_scratch_and_the_commit_deadline(monkeypatch, tmp_path):
    cmds = _run_stage("kaggle.ipynb", monkeypatch, STAGES=["satC"], AFRICA_BACKBONE="dinov3_vitl16_web",
                      SAT_ROBUST="lpft", MAX_HOURS=11.5, T0_AGO=1.0, DRY_RUN=True, SCRATCH="/scratch",
                      **_ns("kaggle.ipynb", tmp_path))
    ft = [c for c in cmds if "rft.sweep" in c and "region_class" in c]
    assert len(ft) == 1 and "--ckpt_dir /scratch/checkpoints" in ft[0]
    assert _sweep_deadline(ft[0].split("CUDA_VISIBLE_DEVICES=0 ")[1]) == 1_000_000.0 + 10.5 * 3600
    assert f"> {tmp_path}/logs/ft_dinov3_vitl16_web_lr3e-05_s0_nfn_rwrc.log 2>&1" in ft[0]


def test_kaggle_setup_keeps_the_image_torch_and_caches_off_working():
    nb = json.loads((ROOT / "notebooks" / "kaggle.ipynb").read_text())
    setup = "".join(nb["cells"][1]["source"])
    assert 'os.environ["RFT_CACHE_DIR"] = f"{SCRATCH}/cache"' in setup and "/kaggle/working" not in setup.split(
        "def pick_scratch")[1].split("SCRATCH = pick_scratch()")[0]
    assert "pip -q install -r requirements-cloud.txt -c /tmp/rft_constraints.txt" in setup
    assert "pip -q install --no-deps -r requirements-cloud-nodeps.txt" in setup
    assert 'assert md.version("torch") == TORCH_BEFORE' in setup
    # pip failures inside `!pip` do not stop the cell: the pinned versions are asserted right after it
    assert 'assert md.version("timm") == "1.0.31"' in setup and "timm==1.0.31" in (
        ROOT / "requirements-cloud.txt").read_text()
    assert 'assert md.version("open_clip_torch") == "4.3.0"' in setup
    assert setup.index('md.version("timm")') > setup.index("requirements-cloud-nodeps.txt")
    assert "import timm, open_clip" in setup.split('md.version("open_clip_torch")')[1]
    req = (ROOT / "requirements-cloud.txt").read_text()
    assert "open_clip" not in "".join(l for l in req.splitlines(True) if not l.startswith("#"))
    assert "open_clip_torch==4.3.0" in (ROOT / "requirements-cloud-nodeps.txt").read_text()


def test_kaggle_notebook_knows_every_satellite_stage():
    from rft import kaggle_stages
    nb = json.loads((ROOT / "notebooks" / "kaggle.ipynb").read_text())
    stage = "".join(nb["cells"][-1]["source"])
    assert f"SAT_STAGES = {kaggle_stages.SAT_STAGES!r}" in stage and "satP" in kaggle_stages.SAT_STAGES
