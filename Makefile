# Kirchhoff-iris tasks. Every tool runs from .venv, never the system python3.
# PYTHON builds the venv: 3.14 locally (torch wheels); CI overrides it with PYTHON=python.

PYTHON ?= /opt/homebrew/bin/python3.14
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup lint format test train smoke sim firmware upload test-hw results maps demo-table backup venv-check

setup:
	@test -x $(BIN)/python || $(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -e '.[dev]'
	git config core.hooksPath .githooks

venv-check:
	@test -x $(BIN)/python || { echo "No $(VENV): run make setup first" >&2; exit 1; }

lint: venv-check
	$(BIN)/ruff format --check .
	$(BIN)/ruff check .
	$(BIN)/mypy

format: venv-check
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

test: venv-check
	$(BIN)/pytest

# Constrained training (S1): writes data/model/weights.json. python -m works even if iCloud hides the .pth.
train: venv-check
	$(BIN)/python -m kiris.train

# End to end against the fake instrument; output goes to a temp folder, never data/raw/.
smoke: venv-check
	$(BIN)/python -m kiris.smoke

# Simulations: S3 (Python) then S4, S5 (LTspice: LTSPICE_EXE, LTSPICE_LIB in .env); write results/.
sim: venv-check
	$(BIN)/python -m kiris.experiments.s3
	$(BIN)/python -m kiris.experiments.s4_report
	$(BIN)/python -m kiris.experiments.s5

# Demo mode's flower table (Q13, roadmap 9.1): writes firmware/kirchhoff_iris/flowers.h.
demo-table: venv-check
	$(BIN)/python -m kiris.demo_table

# Uno firmware: clean build with all warnings; fails only on warnings in firmware/ (DR-10).
firmware: venv-check
	$(BIN)/python -m kiris.firmware_build compile

# Stop and ask before uploading (AGENTS.md item 1). Needs KIRIS_PORT (or --port); never defaults to a port.
upload: venv-check
	$(BIN)/python -m kiris.firmware_build upload

# Real Uno (KIRIS_PORT): stop and ask first, owner present. The guard test fails by design
# when hardware tests run, so it only belongs in make test (where it is skipped).
test-hw: venv-check
	$(BIN)/pytest --hardware -m hardware \
		--deselect tests/test_hardware_marker.py::test_hardware_marker_is_skipped_by_default

# Regenerate results/ from data/raw/ (Q15); E0 so far.
results: venv-check
	$(BIN)/python -m kiris.results

# Board maps for L1 and L2 (roadmap 6.1, 7.1): hardware/layout/<board>.csv and .html.
maps: venv-check
	$(BIN)/python -m kiris.board_map_report

# Local-only files (DR-1, DR-3) are not in git, so copy them to iCloud Drive.
# Set KIRIS_BACKUP_DIR in .env to use another folder. Files deleted locally stay in the backup.
-include .env
BACKUP_DIR := $(or $(KIRIS_BACKUP_DIR),$(HOME)/Library/Mobile Documents/com~apple~CloudDocs/kirchhoff-iris-backup)
BACKUP_FILES := $(wildcard docs AGENTS.md CLAUDE.md .claude .githooks .env hardware/bom.md hardware/ltspice/models build/trial-runs)

backup:
	@mkdir -p "$(BACKUP_DIR)"
	rsync -aR $(BACKUP_FILES) "$(BACKUP_DIR)/"
	@echo "backup: local-only files copied to $(BACKUP_DIR)"
