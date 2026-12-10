"""Tests marked hardware never run unless pytest is given --hardware."""

import pytest


@pytest.mark.hardware
def test_hardware_marker_is_skipped_by_default() -> None:
    pytest.fail("hardware tests must not run without --hardware")
