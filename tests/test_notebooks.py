import ast
import json
import subprocess
import sys
from pathlib import Path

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


def _run_stage(name, monkeypatch, **ns):
    cmds = []

    class R:
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda cmd, shell=True: cmds.append(cmd) or R())
    base = dict(BACKBONE="dinov2_vitb14", TRAIN_SUBSET=40000, DATA="/d", OUT="/o", CKPT="/c", FEAT="/f",
                MAX_HOURS=None, GRID_INDEX=[0], EXTRA="", BEST_LR=None, SEEDS=[1, 2], WISE_RUN=None)
    base.update(ns)
    exec(_stage_cell(name), base)
    return cmds


def test_seeds_stage_rejects_a_single_lr(monkeypatch):
    import pytest

    for name in ("colab.ipynb", "kaggle.ipynb"):
        with pytest.raises(SystemExit, match="per-method dict"):
            _run_stage(name, monkeypatch, STAGE="seeds", BEST_LR=3e-5)


def test_seeds_stage_uses_each_methods_own_lr(monkeypatch):
    cmds = _run_stage("colab.ipynb", monkeypatch, STAGE="seeds", BEST_LR={"ft": 1e-4, "lpft": 1e-5})
    assert len(cmds) == 2
    assert "--method ft --lr 0.0001" in cmds[0] and "--method lpft --lr 1e-05" in cmds[1]
