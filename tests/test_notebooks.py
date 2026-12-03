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
