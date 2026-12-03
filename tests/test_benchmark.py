import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_script_reports_train_and_infer_rates(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "benchmark.py"), "--backbones", "test_vit",
                        "--train_batch", "2", "--infer_batch", "2", "--steps", "1", "--warmup", "1",
                        "--grad_checkpointing", "both", "--device", "cpu", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "benchmark_cpu.json").read_text())
    assert len(res) == 2 and {x["grad_checkpointing"] for x in res} == {False, True}
    assert all(x["train_img_s"] > 0 and x["infer_img_s"] > 0 for x in res)
