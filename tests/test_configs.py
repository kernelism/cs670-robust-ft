from pathlib import Path

from rft.finetune import resolve_cfg
from rft.sweep import expand

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_configs_have_equal_ft_and_lpft_grids_and_load():
    for p in (ROOT / "configs").glob("*.yaml"):
        assert len(expand(p, "ft")) == len(expand(p, "lpft")) == 3
        cfg = resolve_cfg(["--config", str(p)])
        assert cfg["effective_batch"] % cfg["batch_size"] == 0
        assert cfg["weight_decay"] == 0.1 and cfg["epochs"] >= 1
