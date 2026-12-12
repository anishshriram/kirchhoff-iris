"""Pytest setup: hardware tests are skipped unless run with --hardware (make test-hw);
LTspice tests are skipped unless LTspice is set up in .env (never in CI)."""

import pytest

from kiris import config as kiris_config
from kiris import ltspice


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--hardware",
        action="store_true",
        default=False,
        help="run tests marked hardware (real Uno and boards; owner present)",
    )


def _ltspice_ready() -> bool:
    kiris_config.load_env()
    try:
        ltspice.setup()
    except ltspice.LtspiceError:
        return False
    return True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if any("ltspice" in item.keywords for item in items) and not _ltspice_ready():
        skip_lt = pytest.mark.skip(reason="LTspice not set up (LTSPICE_EXE, LTSPICE_LIB)")
        for item in items:
            if "ltspice" in item.keywords:
                item.add_marker(skip_lt)
    if config.getoption("--hardware"):
        return
    skip = pytest.mark.skip(reason="needs real hardware; run with --hardware (owner present)")
    for item in items:
        if "hardware" in item.keywords:
            item.add_marker(skip)
