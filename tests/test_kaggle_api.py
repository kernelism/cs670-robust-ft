import ast
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kaggle_api as K  # noqa: E402
import make_notebooks  # noqa: E402


@pytest.fixture(autouse=True)
def _owner(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")


def _launch_args(*argv):
    ap_args = ["launch", "--name", "cs670-test", *argv, "--dry-run"]
    ns = {}

    def grab(a):
        ns["a"] = a
    real = K.cmd_launch
    K.cmd_launch = grab
    try:
        K.main(ap_args)
    finally:
        K.cmd_launch = real
    return ns["a"]


def _code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _run_stage_cell(nb, monkeypatch, tmp_path, done_runs=()):
    """exec the generated notebook's parameter and stage cells with subprocess faked."""
    out = tmp_path / "outputs"
    for run in done_runs:
        (out / run).mkdir(parents=True)
        (out / run / "run.json").write_text(json.dumps({"status": "done"}))
    cells = _code_cells(nb)
    ns = dict(DATA="/d", OUT=str(out), CKPT="/c", FEAT="/f", WORK=str(tmp_path))
    for line in cells[0].splitlines():
        if re.match(r"^(MAX_HOURS|RESUME_FROM) = ", line):
            exec(line, ns)
    exec(cells[-2], ns)
    cmds = []

    class Ok:
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda cmd, shell=True: cmds.append(cmd) or Ok())
    exec(cells[-1], ns)
    return cmds, ns


def test_best_lr_and_subset_parsing():
    assert K.parse_best_lr("ft=3e-5,lpft=1e-5") == {"ft": 3e-5, "lpft": 1e-5}
    assert K.parse_best_lr(None) is None
    with pytest.raises(SystemExit):
        K.parse_best_lr("lp=1e-3")
    assert K.parse_subset("none") is None and K.parse_subset("40000") == 40000


def test_kernel_names_must_carry_the_prefix():
    K.check_slug("cs670-run3")
    for bad in ("notebook26e519d77b", "cs670_run3", "CS670-run3"):
        with pytest.raises(SystemExit):
            K.check_slug(bad)


def test_launch_params_fill_every_notebook_parameter_once():
    a = _launch_args("--stages", "seeds", "wise", "analysis", "--resume-from", "someone/cs670-run2",
                     "--best-lr", "ft=3e-5,lpft=1e-5", "--wise-seeds", "0", "1", "2", "--train-subset", "none",
                     "--max-hours", "10.5")
    p = K.launch_params(a)
    assert p["WISE_RUN"] == [f"lpft_dinov2_vitb14_lr1e-05_s{s}" for s in (0, 1, 2)]
    nb = make_notebooks.kaggle_notebook(p)
    src = "\n".join(_code_cells(nb))
    for name, value in p.items():
        assert len(re.findall(rf"^{name} = ", src, re.M)) == 1
        assert f"{name} = {value!r}   # set by scripts/kaggle_api.py" in src
    for cell in _code_cells(nb):   # still valid python once the ! / % magics are dropped
        ast.parse("".join(l + "\n" for l in cell.splitlines() if not l.lstrip().startswith(("!", "%"))))


def test_unknown_or_missing_parameters_are_rejected():
    with pytest.raises(ValueError):
        make_notebooks.kaggle_notebook({"DATA": "/x"})
    with pytest.raises(SystemExit, match="best-lr"):
        K.launch_params(_launch_args("--stages", "seeds"))
    with pytest.raises(SystemExit, match="wise"):
        K.launch_params(_launch_args("--stages", "wise"))
    with pytest.raises(SystemExit, match="lpft"):
        K.launch_params(_launch_args("--stages", "wise", "--wise-seeds", "0", "--best-lr", "ft=1e-4"))


def test_generated_commands_for_seeds_then_one_wise_per_seed(monkeypatch, tmp_path):
    a = _launch_args("--stages", "seeds", "wise", "--best-lr", "ft=3e-5,lpft=1e-5", "--wise-seeds", "0", "1", "2",
                     "--train-subset", "none")
    nb = make_notebooks.kaggle_notebook(K.launch_params(a))
    runs = [f"lpft_dinov2_vitb14_lr1e-05_s{s}" for s in (0, 1, 2)]
    cmds, _ = _run_stage_cell(nb, monkeypatch, tmp_path, done_runs=runs)
    assert len(cmds) == 5
    assert "--method ft --lr 3e-05 --seeds 1 2" in cmds[0] and "--method lpft --lr 1e-05 --seeds 1 2" in cmds[1]
    assert all("--train_subset" not in c and "--gpus 0,1" in c and "--deadline" in c for c in cmds[:2])
    deadlines = {c.split("--deadline ")[1].split()[0] for c in cmds[:2]}
    assert len(deadlines) == 1
    for cmd, run in zip(cmds[2:], runs):
        assert cmd.startswith("python -m rft.wise --backbone dinov2_vitb14")
        assert f"--lp_head {tmp_path}/outputs/lp_dinov2_vitb14/head.pt" in cmd
        assert f"--ft_ckpt /c/{run}/best.pt --run wise_{run}" in cmd


def test_wise_skips_unfinished_runs_and_fails_the_stage_after_the_others(monkeypatch, tmp_path, capsys):
    a = _launch_args("--stages", "wise", "analysis", "--wise-runs", "lpft_a", "lpft_b", "lpft_c")
    nb = make_notebooks.kaggle_notebook(K.launch_params(a))
    (tmp_path / "outputs" / "lpft_b").mkdir(parents=True)
    (tmp_path / "outputs" / "lpft_b" / "run.json").write_text(json.dumps({"status": "incomplete"}))
    with pytest.raises(SystemExit, match="lpft_b \\(incomplete\\)"):
        cmds, _ = _run_stage_cell(nb, monkeypatch, tmp_path, done_runs=["lpft_a", "lpft_c"])
    out = capsys.readouterr().out
    assert "--run wise_lpft_a" in out and "--run wise_lpft_c" in out and "--run wise_lpft_b" not in out
    assert "analysis" in out and "not run" in out


def test_launch_metadata_is_private_gpu_t4x2_with_code_and_resume_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(K, "is_dataset", lambda ref: ref.endswith("-data"))
    pushed = []
    monkeypatch.setattr(K, "push_kernel", lambda folder: pushed.append(folder))
    for resume, ds, ks in (("someone/cs670-run2", [], ["someone/cs670-run2"]),
                           ("someone/run2-data", ["someone/run2-data"], [])):
        a = _launch_args("--stages", "analysis", "--resume-from", resume)
        a.dry_run = False
        K.cmd_launch(a)
        meta = json.loads((tmp_path / "_kernels" / "cs670-test" / "kernel-metadata.json").read_text())
        assert meta["id"] == "someone/cs670-test" and meta["title"] == "cs670-test"
        assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
        assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["kernel_type"] == "notebook"
        assert meta["dataset_sources"] == [K.CODE_DATASET, *ds] and meta["kernel_sources"] == ks
        nb = json.loads((tmp_path / "_kernels" / "cs670-test" / meta["code_file"]).read_text())
        assert f"RESUME_FROM = {resume!r}" in "\n".join(_code_cells(nb))
    assert len(pushed) == 2


def test_resolve_input_finds_kernel_and_dataset_mounts(tmp_path):
    ns = {"os": __import__("os"), "glob": __import__("glob")}
    exec(make_notebooks.RESOLVE_INPUT, ns)
    resolve = ns["resolve_input"]
    (tmp_path / "notebooks" / "me" / "run2").mkdir(parents=True)
    (tmp_path / "datasets" / "me" / "code").mkdir(parents=True)
    (tmp_path / "old-layout").mkdir()
    assert resolve("me/run2", str(tmp_path)) == f"{tmp_path}/notebooks/me/run2"
    assert resolve("me/code", str(tmp_path)) == f"{tmp_path}/datasets/me/code"
    assert resolve("me/old-layout", str(tmp_path)) == f"{tmp_path}/old-layout"
    assert resolve("/kaggle/input/x") == "/kaggle/input/x"
    with pytest.raises(SystemExit, match="not mounted"):
        resolve("me/missing", str(tmp_path))


def test_fetch_kernel_copies_results_but_not_checkpoints_data_or_code(tmp_path, capsys):
    src = tmp_path / "input" / "notebooks" / "me" / "run2"
    files = ["outputs/benchmark_cuda.json", "outputs/lp_x/run.json", "outputs/lp_x/preds_test.parquet",
             "outputs/lp_x/head.pt", "analysis/runs.csv", "checkpoints/r/best.pt", "checkpoints/r/last.pt",
             "fmow/compact/metadata.parquet", "fmow/compact/images/train.zip", "features/d/train.npy",
             "code/rft/__init__.py", "code/sweep_ft_x.log", "code/rft/sweep_x.log", "__results__.html"]
    for f in files:
        (src / f).parent.mkdir(parents=True, exist_ok=True)
        (src / f).write_text("{}" if f.endswith("run.json") else "x")
    (src / "outputs/lp_x/run.json").write_text(json.dumps({"status": "done", "epoch": 5, "best_acc": 0.6}))
    work = tmp_path / "working"
    work.mkdir()
    script = K.fetch_script("me/run2").replace('"/kaggle/input", "/kaggle/working"', f'"{tmp_path}/input", "{work}"')
    exec(compile(script, "fetch.py", "exec"), {})
    got = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file())
    assert got == ["analysis/runs.csv", "code/sweep_ft_x.log", "manifest.json", "outputs/benchmark_cuda.json",
                   "outputs/lp_x/preds_test.parquet", "outputs/lp_x/run.json"]
    m = json.loads((work / "manifest.json").read_text())
    assert m["mount"] == str(src) and m["fmow_compact"] == ["images", "metadata.parquet"]
    assert m["runs"]["lp_x"]["status"] == "done"
    assert m["skipped"]["checkpoints"]["files"] == 2


@pytest.mark.parametrize("name,keep", [
    ("outputs/ft_x/preds_test.parquet", True), ("outputs/ft_x/run.json", True), ("analysis/runs.csv", True),
    ("code/sweep_ft_x.log", True), ("outputs/benchmark_cuda.json", True), ("cs670-run3.log", True),
    ("checkpoints/ft_x/best.pt", False), ("outputs/lp_x/head.pt", False), ("fmow/compact/metadata.parquet", False),
    ("features/dinov2_vitb14/train.npy", False), ("code/rft/models.py", False), ("code/rft/sweep_x.log", False),
])
def test_download_pattern(name, keep):
    assert bool(re.search(K.KEEP_PATTERN, name)) == keep


def test_code_upload_is_git_head_with_one_rft_package(tmp_path):
    sha = K.build_code_upload(tmp_path)
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert sha == head
    names = zipfile.ZipFile(tmp_path / "code.zip").namelist()
    assert [n for n in names if n.endswith("rft/__init__.py")] == ["rft/__init__.py"]
    assert "scripts/fmow_v1.1_metadata.parquet" in names
    meta = json.loads((tmp_path / "dataset-metadata.json").read_text())
    assert meta["id"] == K.CODE_DATASET
    assert sorted(p.name for p in tmp_path.iterdir()) == ["code.zip", "dataset-metadata.json"]
