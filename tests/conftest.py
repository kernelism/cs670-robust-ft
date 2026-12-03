import pytest

from rft.synthetic import make_synthetic_contract


@pytest.fixture(scope="session")
def contract(tmp_path_factory):
    """A tiny dataset in the PLAN.md data contract (4 classes, all 5 splits, an 'Other' region)."""
    return make_synthetic_contract(tmp_path_factory.mktemp("fmow_compact"))
