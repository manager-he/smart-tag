import pytest

from smart_tag.data import generate


@pytest.fixture(scope="session")
def items():
    return generate(n_users=8, seed=1)


@pytest.fixture(scope="session")
def split(items):
    from smart_tag.benchmark.runner import split_temporal

    return split_temporal(items)
