# Kirchhoff-iris

An Iris-flower classifier whose neural-network math is done by resistors and op-amps on breadboards, not by software. Ohm's law multiplies, Kirchhoff's current law adds, and precision rectifiers provide ReLU. An Arduino Uno sets the four inputs and reads every node.

**The point:** predict every node voltage to within ±5 mV RMS from measured parts, and explain all the error between ideal math and real hardware.

- Network: 4 → 4 → 3, ReLU hidden layer, biases on every neuron
- Hardware: Elegoo Uno R3, 4× MCP4725 DACs (via a TCA9548A mux), 3× ADS1115 ADCs, 9× MCP6002 op-amps, 1N4148 diodes, 1% resistors, SSD1306 OLED
- Status: **network trained; circuit model matches it exactly with ideal parts; instrument, ADC calibration, resistor jig and a one-neuron test board working; parts picked for every position (`data/build/placement.csv`); next: sorting the 10k resistors, then the Monte Carlo and full-netlist simulations before building layer 1**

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
Needs Python 3.14 (Homebrew's `/opt/homebrew/bin/python3.14` by default; override with `make setup PYTHON=...`). Every target runs tools from `.venv`. Copy `.env.example` to `.env` for local settings. `KIRIS_PORT` selects the real instrument; left blank, the simulated instrument is used.

```sh
make setup     # create .venv, install the package and activate the git hooks
make lint      # format check, lint, strict type check
make test      # unit tests, no hardware required
make train     # constrained training; writes data/model/weights.json
make smoke     # whole pipeline against the simulated instrument
make sim       # LTspice simulations of one neuron and one inverter; writes results/S4
make maps      # L1 and L2 hole maps from placement.csv; writes hardware/layout/ (print the .html)
make firmware  # compile the Uno firmware; fails on any warning in firmware/
make upload    # upload it to the Uno on KIRIS_PORT (owner only)
make backup    # copy the local-only files (notes, agent config) to iCloud Drive
```

`make sim` needs LTspice: set `LTSPICE_EXE` to its executable and `LTSPICE_LIB` to its library folder (the one holding `sub/` and `cmp/`). The op-amp is LTspice's general-purpose `level2` model set to MCP6002 datasheet values; netlists are generated into `hardware/ltspice/s4/`.

`make firmware` uses the arduino-cli bundled with Arduino IDE 2 (set `ARDUINO_CLI` to use another) and the libraries Adafruit MCP4725, Adafruit ADS1X15 and U8g2.

## Instrument firmware
The Uno answers plain-text lines at 115200 baud and returns raw ADC codes only; the PC does every conversion.

| Command | Reply | Does |
|---|---|---|
| `SET c1 c2 c3 c4` | `OK SET` | sets the four input DACs (codes 0–4095) |
| `MEAS n` | n × `D <16 codes>`, then `END MEAS n slow` | n rounds of all 16 channels (below) |
| `JIG n` | n × `J <3 codes>`, then `END JIG n slow` | the resistor jig channels |
| `CH k v` | `OK CH` | sets the DAC on mux channel k (the spare is channel 6) |
| `PING` | `OK PING` | keep-alive |
| `VER` | `VER kirchhoff_iris <git hash> <settings>` | firmware version and fixed settings |

Four ADS1115 read the boards, with ref on input A3 of every chip. Each round reads A0, A1 and A2 against A3 on all four chips at once (so every code is a node minus ref, measured on one chip), then A3 alone on each chip. A `D` line sends x1 x2 x3, h1 h2 h3, y1 y2 y3, x4 h4 spare, then ref on chips 1–4; `meas.csv` stores the same raw codes in node order (x1–x4, h1–h4, y1–y3, spare, ref_1–ref_4) and `metadata.json` names the layout in `adc.mode` (`diff4`). Firmware before this layout sent 12 single-ended codes (x1–x4, h1–h4, y1–y3, ref) and no `adc` in `VER`; those runs still load as `se3`.

C0 calibrates whichever layout the firmware reports. For `diff4`, A0–A2 of every chip go on the spare DAC and every A3 on the ref node. Each differential channel is fitted onto ADS #3 A0−A3, and each single-ended ref onto ADS #3 A3 (offset only). Calibration files record `format: 2` and `adc_mode`; older files (no `format`) are single-ended and stay valid for the runs they were pinned for. `c0 compare` compares only within one layout.

`slow` counts conversions whose ready pin (ALERT/RDY) didn't signal completion in time; it should be 0. Errors reply `ERR <reason>`. With no command for 3 s, every DAC returns to mid-scale and the Uno prints `FAILSAFE`.

## Measurements
Each command writes one run folder to `data/raw/` (on the real Uno, with `KIRIS_PORT` set) or to `build/fake-runs/` (simulated). Run folders are never changed afterwards; `make results` rebuilds every figure from them.

```sh
python -m kiris.capture jig 20 --takes 3 --experiment Parts --notes "<position ID>; ..."  # one resistor in the jig
python -m kiris.capture meas 200 --set 2048 2048 2048 2048 --takes 3 --experiment C1 ...  # Vos; a 200-round hold first
python -m kiris.picker                                            # pick parts, write data/build/placement.csv
python -m kiris.experiments.pack select                            # sort 40 captured 10k Pack parts into bags
python -m kiris.experiments.pack select --write-placement          # also fill the 23 Rf/inverter measured values
python -m kiris.experiments.pack select --update-placement         # bags fixed: take re-measured values (notes "re-measure: take 1 = #25, ...")
python -m kiris.experiments.c0 run --power "laptop battery"     # ADC calibration run (harness per VER's adc layout)
python -m kiris.experiments.c0 fit data/raw/C0_<...>             # write its calibration file
python -m kiris.experiments.c0 compare data/raw/C0_<...>         # against the pinned file; changes nothing
python -m kiris.experiments.ads_check --before data/raw/<run> --swapped data/raw/<run>  # two channels on one node, wires swapped
python -m kiris.experiments.bench run --input x1 --power "laptop battery"  # sweep the test neuron
python -m kiris.experiments.l1_sweep c2 --xbar x1bar x2bar x3bar --power "laptop battery"  # L1 input inverters
python -m kiris.experiments.l1_sweep c4 --neuron h2 --show       # print one hidden neuron's ReLU sweep plan
```

The BENCH sweep, C1 Vos runs and `ads_check` read both layouts. With the four-chip layout the test neuron is wired x1–x3 to ADS #1 A0–A2, h to ADS #2 A0, the op-amp output to ADS #2 A1 and the ref divider to ADS #4 A2, with ref on every A3. A real run needs a C0 pin of its own layout. A C1 capture starts with a 200-round hold at rest (take 1 of `meas.csv`). If h, the op-amp output or x1–x3 minus ref wander 0.5 mV or more in 20-round means, no Vos takes are measured; `--hold` on other MEAS runs only warns. E1a still needs the single-ended firmware, because it reads x4 on ADS #1 A3.

The L1 sweeps need the four-chip layout. C2 reads up to three x̄ lines on ADS #3 A0–A2 (y1–y3, jig unplugged) while x1–x4 are swept in turn. C4 sweeps one input of one hidden neuron, with its (−) node on ADS #4 A2 and its op-amp output on y3 (`--out`). The plan picks the input and, where the kink is out of range with the others at 2048, holds some inputs at ±1 V; `--show` prints it without measuring. The C4 model takes the parts from `placement.csv`, the x̄ lines from the C2 runs before it, and Vos from the neuron's own (−) reading.

The pack selector reads complete `Pack_*` jig runs from `data/raw/`, writes `results/pack/summary.json` and `bags.csv`, and reports excluded parts and the largest pair mismatch. It refuses incomplete runs, a mismatch over 0.05%, or an attempt to replace existing placement values. The test-neuron sweep is compared with a model built from measured parts: `data/build/bench.json` names the jig run of each part and the run that measured the op-amp offset.

## Results
_Not yet. The analysis ladder (model levels M1–M5), margin plot and pass/fail will appear here._
