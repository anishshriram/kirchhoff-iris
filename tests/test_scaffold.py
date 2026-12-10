"""Package, paths, local settings and the hardware marker."""

import kiris
from kiris import config, paths


def test_package_has_version() -> None:
    assert kiris.__version__


def test_paths_live_inside_repo() -> None:
    assert (paths.REPO_ROOT / "pyproject.toml").is_file()
    for p in (paths.WEIGHTS_JSON, paths.PLACEMENT_CSV, paths.RAW_DIR, paths.CALIBRATION_DIR):
        assert p.is_relative_to(paths.REPO_ROOT)


def test_default_is_fake_instrument() -> None:
    assert config.serial_port({}) is None


def test_blank_port_means_fake_instrument() -> None:
    assert config.serial_port({"KIRIS_PORT": "  "}) is None


def test_port_given_explicitly() -> None:
    assert config.serial_port({"KIRIS_PORT": "/dev/cu.usbmodem1"}) == "/dev/cu.usbmodem1"


def test_ltspice_exe() -> None:
    assert config.ltspice_exe({}) is None
    assert config.ltspice_exe({"LTSPICE_EXE": "/x/LTspice"}) == "/x/LTspice"
