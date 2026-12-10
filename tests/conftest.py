"""Pytest setup: hardware tests are skipped unless run with --hardware (make test-hw)."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--hardware",
        action="store_true",
        default=False,
        help="run tests marked hardware (real Uno and boards; owner present)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--hardware"):
        return
    skip = pytest.mark.skip(reason="needs real hardware; run with --hardware (owner present)")
    for item in items:
        if "hardware" in item.keywords:
            item.add_marker(skip)
