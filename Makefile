# Kirchhoff-iris tasks. Every tool runs from .venv, never the system python3.
# PYTHON builds the venv: 3.14 locally (torch wheels); CI overrides it with PYTHON=python.

PYTHON ?= /opt/homebrew/bin/python3.14
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup lint format test train smoke sim firmware upload test-hw results venv-check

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

smoke:
	@echo "smoke: not implemented yet"

sim:
	@echo "sim: not implemented yet"

firmware:
	@echo "firmware: not implemented yet"

# Stop and ask before uploading (AGENTS.md item 1). This target never opens the port.
upload:
	@echo "upload: not implemented yet"

test-hw:
	@echo "test-hw: not implemented yet"

results:
	@echo "results: not implemented yet"
