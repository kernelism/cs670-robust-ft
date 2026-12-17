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
    monkeypatch.setattr(K, "kernel_status", lambda ref: "COMPLETE")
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
    ("logs/ft_x.log", True), ("outputs/session0.json", True), ("outputs/weights/clip_vitl14.json", True),
    ("checkpoints/ft_x/best.pt", False), ("checkpoints/ft_x/last.pt", False), ("outputs/lp_x/head.pt", False), ("fmow/compact/metadata.parquet", False),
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



# ----------------------------------------------------------------------------- satellite stages (dry run)
SIX = ("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m", "clip_vitl14", "skyclip_vitl14")
DATA = ("--data", "someone/cs670-run2")
SAT_A = ("dinov3_vitl16_sat", "dinov3_vitl16_web", "satlas_swinv2b")


def _sat_cmds(monkeypatch, *argv):
    """kaggle_api's own --dry-run preview of the generated notebook; returns the recorded shell commands."""
    a = _launch_args(*argv, *DATA)
    nb = make_notebooks.kaggle_notebook(K.launch_params(a))
    return K.preview_commands(nb)


def _by(cmds, *subs):
    return [c for c in cmds if all(x in c for x in subs)]


def test_session0_dry_run_smokes_all_six_on_both_gpus_and_merges(monkeypatch):
    cmds = _sat_cmds(monkeypatch, "--stages", "session0")
    smoke = _by(cmds, "scripts/smoke_backbones.py", "--device cuda")
    assert len(smoke) == 2 and {c.split()[0] for c in smoke} == {"CUDA_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES=1"}
    keys = [k for c in smoke for k in c.split("--keys ")[1].split(" --")[0].split()]
    assert sorted(keys) == sorted(SIX)
    assert all("--micro 32 16" in c and "--steps 20" in c for c in smoke)
    merge = _by(cmds, "--merge")
    assert len(merge) == 1 and merge[0].endswith("--out /kaggle/working/outputs/session0.json")


def _check_full_family(cmds, keys):
    cmds = [c for c in cmds if "region_class" not in c]   # satC's reweighted FT is checked on its own
    for k in keys:
        assert len(_by(cmds, f"rft.features --backbone {k} ", "--out <SCRATCH>/features/")) == 1
        lp = _by(cmds, "rft.linear_probe", f"--backbone {k} ")
        assert len(lp) == 1 and f"--config configs/{k}.yaml" in lp[0]
        ft = _by(cmds, f"rft.sweep configs/{k}.yaml --method ft --seeds 0 ")
        assert len(ft) == 1 and "--ckpt_dir <SCRATCH>/checkpoints" in ft[0] and "--deadline" in ft[0]
        assert len(_by(cmds, f"rft.sweep configs/{k}.yaml --method lpft --seeds 0 ")) == 1
        w = _by(cmds, "rft.wise", f"--backbone {k} ", f"lpft_{k}_lr3e-05_s0/final.pt")
        assert len(w) == 1 and f"--config configs/{k}.yaml" in w[0]
        assert f"--lp_head /kaggle/working/outputs/lp_{k}/head.pt" in w[0]
        assert f"--ft_ckpt <SCRATCH>/checkpoints/lpft_{k}_lr3e-05_s0/final.pt" in w[0] and "best.pt" not in w[0]


def test_satA_dry_run_commands(monkeypatch):
    cmds = _sat_cmds(monkeypatch, "--stages", "satA")
    _check_full_family(cmds, SAT_A)
    assert not _by(cmds, "prithvi") and not _by(cmds, "clip")
    # wilds_eval on every finished run: 3 LP + 3 FT + 3 LP-FT + 3 WiSE (all alphas of each)
    ev = _by(cmds, "rft.wilds_eval")
    assert len(ev) == 12
    wise_ev = [c for c in ev if "/wise_" in c]
    assert len(wise_ev) == 3 and all(c.count("/a") == 7 for c in wise_ev)


def test_satP_dry_run_is_prithvis_whole_family(monkeypatch):
    cmds = _sat_cmds(monkeypatch, "--stages", "satP")
    _check_full_family(cmds, ("prithvi_eo2_300m",))
    assert all("prithvi" in c for c in cmds if "rft." in c)
    assert len(_by(cmds, "rft.wilds_eval")) == 4


@pytest.mark.parametrize("robust", ["lpft", "wise"])
def test_satB_dry_run_commands(monkeypatch, robust):
    cmds = _sat_cmds(monkeypatch, "--stages", "satB", "--sat-robust", robust)
    for k in ("clip_vitl14", "skyclip_vitl14", "remoteclip_vitl14"):
        assert len(_by(cmds, f"rft.zeroshot --backbone {k} --out /kaggle/working/outputs/zeroshot_{k}/head.pt")) == 1
        assert len(_by(cmds, f"rft.evaluate --backbone {k} --run zeroshot_{k} ")) == 1
        lp = _by(cmds, "rft.linear_probe", f"--backbone {k} ")
        assert len(lp) == 1 and f"--config configs/{k}.yaml" in lp[0]
    # SkyCLIP and RemoteCLIP: features, LP, zero-shot only
    for k in ("skyclip", "remoteclip"):
        assert not _by(cmds, f"rft.sweep configs/{k}_vitl14.yaml") and not _by(cmds, "rft.wise", k)
    # CLIP-L: ft (random head), ft_zs, lpft, WiSE from the LP head and wise_zs from the zero-shot head
    for m in ("ft", "ft_zs", "lpft"):
        assert len(_by(cmds, f"rft.sweep configs/clip_vitl14.yaml --method {m} --seeds 0 ")) == 1
    w = _by(cmds, "rft.wise", "--backbone clip_vitl14 ")
    assert len(w) == 2
    assert _by(w, "--lp_head /kaggle/working/outputs/lp_clip_vitl14/head.pt",
               "--ft_ckpt <SCRATCH>/checkpoints/lpft_clip_vitl14_lr3e-05_s0/final.pt")
    assert _by(w, "--lp_head /kaggle/working/outputs/zeroshot_clip_vitl14/head.pt",
               "--ft_ckpt <SCRATCH>/checkpoints/ft_zs_clip_vitl14_lr3e-05_s0/final.pt")
    # DINOv3-sat seeds 1-2: FT + the chosen robust variant (lpft; wise = lpft + WiSE on it)
    for seed in (1, 2):
        assert len(_by(cmds, f"configs/dinov3_vitl16_sat.yaml --method ft --seeds {seed} ")) == 1
        assert len(_by(cmds, f"configs/dinov3_vitl16_sat.yaml --method lpft --seeds {seed} ")) == 1
        ws = _by(cmds, "rft.wise", f"lpft_dinov3_vitl16_sat_lr3e-05_s{seed}/final.pt")
        assert len(ws) == (1 if robust == "wise" else 0)
    assert not _by(cmds, "best.pt")
    # satA's jobs carried over after satB's own (skipped at run time when already done)
    _check_full_family(cmds, SAT_A)
    # order: fixed DINOv3 FT seed 0 first, CLIP-L ft_zs before satA's carry-over, CLIP-L FT/LP-FT after Satlas FT
    sweeps = _by(cmds, "rft.sweep")
    assert [c.split("rft.sweep ")[1].split(" --index")[0] for c in sweeps[:2]] == [
        "configs/dinov3_vitl16_web.yaml --method ft --seeds 0", "configs/dinov3_vitl16_sat.yaml --method ft --seeds 0"]
    first_sat_a = cmds.index(_by(cmds, "rft.features --backbone dinov3_vitl16_sat ")[0])
    assert cmds.index(_by(cmds, "rft.sweep configs/clip_vitl14.yaml --method ft_zs ")[0]) < first_sat_a
    satlas_ft = cmds.index(_by(cmds, "rft.sweep configs/satlas_swinv2b.yaml --method ft --seeds 0 ")[0])
    assert satlas_ft > first_sat_a
    for m in ("ft", "lpft"):
        assert cmds.index(_by(cmds, f"rft.sweep configs/clip_vitl14.yaml --method {m} ")[0]) > satlas_ft
    assert max(cmds.index(c) for c in _by(cmds, "rft.sweep configs/dinov3_vitl16_sat.yaml --method", "--seeds 1 ")) > \
        max(cmds.index(c) for c in _by(cmds, "rft.sweep configs/clip_vitl14.yaml"))   # DINOv3-sat seeds 1-2 last
    assert not _by(cmds, "--feat_norm")


def test_satB_clip_full_adds_keys_and_keeps_clip_l(monkeypatch):
    cmds = _sat_cmds(monkeypatch, "--stages", "satB", "--sat-robust", "lpft", "--clip-full", "remoteclip_vitl14")
    assert len(_by(cmds, "rft.sweep configs/remoteclip_vitl14.yaml")) == 3 and len(_by(cmds, "rft.wise", "remoteclip")) == 2
    assert len(_by(cmds, "rft.sweep configs/clip_vitl14.yaml")) == 3 and len(_by(cmds, "rft.wise", "--backbone clip_vitl14 ")) == 2


def test_satC_dry_run_is_the_reweighted_ft_then_the_carried_over_jobs(monkeypatch):
    cmds = _sat_cmds(monkeypatch, "--stages", "satC", "--africa-backbone", "satlas_swinv2b", "--sat-robust", "lpft")
    ft = _by(cmds, "rft.sweep")
    assert ft[0].split("CUDA_VISIBLE_DEVICES=0 ")[1].startswith(
        "python -m rft.sweep configs/satlas_swinv2b.yaml --method ft ")
    assert " -- " in ft[0] and "--loss_weights region_class" in ft[0].split(" -- ")[1]
    assert len(_by(cmds, "region_class")) == 1
    assert _by(cmds, "rft.wilds_eval", "/kaggle/working/outputs/ft_satlas_swinv2b_lr3e-05_s0_nfn_rwrc")
    assert _by(cmds, "rft.wilds_eval", "/kaggle/working/outputs/ft_satlas_swinv2b_lr3e-05_s0_nfn")
    assert not _by(cmds, "/kaggle/working/outputs/ft_satlas_swinv2b_lr3e-05_s0 ")
    assert _by(cmds, "configs/dinov3_vitl16_sat.yaml --method lpft --seeds 2 ")   # satB carry-over
    r512 = _by(cmds, "satlas_swinv2b_r512")                                        # Satlas LP @512
    assert len(_by(r512, "rft.features", "--input_size 512")) == len(_by(r512, "rft.linear_probe", "--input_size 512")) == 1
    assert _by(r512, "rft.wilds_eval", "/kaggle/working/outputs/lp_satlas_swinv2b_r512")
    _check_full_family([c for c in cmds if c not in r512], SAT_A)                  # satA carry-over


def test_satellite_stage_parameters_are_required_and_budget_defaults(monkeypatch):
    with pytest.raises(SystemExit, match="sat-robust"):
        K.launch_params(_launch_args("--stages", "satB", *DATA))
    with pytest.raises(SystemExit, match="africa-backbone"):
        K.launch_params(_launch_args("--stages", "satC", "--sat-robust", "lpft", *DATA))
    with pytest.raises(SystemExit, match="sat-robust"):
        K.launch_params(_launch_args("--stages", "satC", "--africa-backbone", "satlas_swinv2b", *DATA))
    for stage in ("session0", "satA", "satP"):
        with pytest.raises(SystemExit, match="--data"):
            K.launch_params(_launch_args("--stages", stage))
    p = K.launch_params(_launch_args("--stages", "satB", "--sat-robust", "wise", *DATA))
    assert p["MAX_HOURS"] == 11.5 and p["SAT_ROBUST"] == "wise" and "AFRICA_BACKBONE" not in p
    assert K.launch_params(_launch_args("--stages", "ft"))["MAX_HOURS"] == 11
    assert K.launch_params(_launch_args("--stages", "satA", "--max-hours", "10", *DATA))["MAX_HOURS"] == 10
    assert K.launch_params(_launch_args("--stages", "satP", *DATA))["STAGES"] == ["satP"]


def test_launch_attaches_data_and_refuses_an_incomplete_resume_source(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(K, "is_dataset", lambda ref: False)
    monkeypatch.setattr(K, "push_kernel", lambda folder: None)
    states = {"someone/cs670-sata": "ERROR"}
    monkeypatch.setattr(K, "kernel_status", lambda ref: states[ref])
    a = _launch_args("--stages", "satB", "--sat-robust", "lpft", "--resume-from", "someone/cs670-sata",
                     "--data", "someone/cs670-run2")
    a.dry_run = False
    with pytest.raises(SystemExit, match="not COMPLETE"):
        K.cmd_launch(a)
    states["someone/cs670-sata"] = "COMPLETE"
    K.cmd_launch(a)
    meta = json.loads((tmp_path / "_kernels" / "cs670-test" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["someone/cs670-sata", "someone/cs670-run2"]
    assert meta["dataset_sources"] == [K.CODE_DATASET]


def test_a_teammate_launches_satP_with_his_own_code_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(K, "is_dataset", lambda ref: True)
    monkeypatch.setattr(K, "push_kernel", lambda folder: None)
    a = _launch_args("--stages", "satP", "--data", "mate/fmow-compact", "--code-dataset", "mate/cs670-code")
    a.dry_run = False
    K.cmd_launch(a)
    meta = json.loads((tmp_path / "_kernels" / "cs670-test" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["mate/cs670-code", "mate/fmow-compact"]
