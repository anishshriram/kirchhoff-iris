# Kirchhoff-iris

An Iris-flower classifier whose neural-network math is done by resistors and op-amps on breadboards, not by software. Ohm's law multiplies, Kirchhoff's current law adds, and precision rectifiers provide ReLU. An Arduino Uno sets the four inputs and reads every node.

**The point:** predict every node voltage to within ±5 mV RMS from measured parts, and explain all the error between ideal math and real hardware.

- Network: 4 → 4 → 3, ReLU hidden layer, biases on every neuron
- Hardware: Elegoo Uno R3, 4× MCP4725 DACs (via a TCA9548A mux), 3× ADS1115 ADCs, 9× MCP6002 op-amps, 1N4148 diodes, 1% resistors, SSD1306 OLED
- Status: **network trained; circuit model (op-amp by op-amp, every resistor by position ID) matches it exactly with ideal parts; resistor picker next**

## Repository layout
| Path | Contents |
|---|---|
| `kiris/` | Python package: training, circuit model, resistor picker, Monte Carlo, netlist generator, instrument link, experiments |
| `tests/` | Unit and smoke tests (no hardware needed) |
| `firmware/` | Uno sketch: instrument mode and standalone OLED demo |
| `hardware/` | LTspice sources and board layouts |
| `data/` | `model/weights.json`, `build/placement.csv`, `calibration/`, `raw/` (append-only measurements) |
| `results/` | Figures and tables, rebuilt by `make results` |

Design notes, the build log and stage reports are kept outside the repository.

## Getting started
Needs Python 3.14 (Homebrew's `/opt/homebrew/bin/python3.14` by default; override with `make setup PYTHON=...`). Every target runs tools from `.venv`. Copy `.env.example` to `.env` for local settings. `KIRIS_PORT` will select the real instrument; left blank, the simulated instrument (not built yet) will be used.

```sh
make setup     # create .venv, install the package and activate the git hooks
make lint      # format check, lint, strict type check
make test      # unit tests, no hardware required
make train     # constrained training; writes data/model/weights.json
make smoke     # whole pipeline against a simulated instrument (not implemented yet)
make backup    # copy the local-only files (notes, agent config) to iCloud Drive
```

## Results
_Not yet. The analysis ladder (model levels M1–M5), margin plot and pass/fail will appear here._
