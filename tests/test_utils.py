import torch

from rft.utils import amp_dtype, get_device


def test_get_device_returns_a_usable_torch_device():
    d = get_device()
    assert isinstance(d, torch.device)
    assert d.type in {"cuda", "mps", "cpu"}
    torch.zeros(1, device=d)


def test_get_device_respects_explicit_override():
    assert get_device("cpu").type == "cpu"


def test_amp_is_disabled_off_cuda():
    assert amp_dtype(torch.device("cpu")) is None
    assert amp_dtype(torch.device("mps")) is None


def test_two_cpu_colab_still_gets_two_loader_workers(monkeypatch):
    from rft import utils

    monkeypatch.setattr(utils.os, "cpu_count", lambda: 2)
    assert utils.default_num_workers(torch.device("cuda")) == 2
    assert utils.default_num_workers(torch.device("cpu")) == 0
