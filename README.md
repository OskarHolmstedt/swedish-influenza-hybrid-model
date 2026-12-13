# flu-hybrid: a hybrid neural–renewal influenza forecaster

Oskar Holmstedt, Chalmers University of Technology and University of Gothenburg

A model for the
[Swedish Influenza Forecast Hub](https://github.com/philipgerlee/swedish_forecasting_hub),
submitted as `holmstedt-hybrid`. It forecasts weekly laboratory-confirmed influenza cases for Sweden (`SE`),
Skåne (`SE-M`) and Västra Götaland (`SE-O`), 1–4 weeks ahead, as hub-format
point forecasts.

A GRU reads the last twelve weeks and estimates the current epidemic state:
incidence, growth rate and remaining susceptible capacity. A daily renewal
equation with susceptible depletion carries that state forward 28 days, with a
learned calendar modulation of transmission. Everything is trained jointly on
past seasons with a negative-binomial likelihood. The full description is in
[docs/model-note.pdf](docs/model-note.pdf).

The model reads only the hub's own data files and calendar dates computed in
code.

## Install

Python 3.9 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e .
```

On Linux, install the CPU build of PyTorch first to avoid several gigabytes of
GPU libraries:

```bash
.venv/bin/pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` pins the versions used to produce the packaged weights and
the backtest files.

## Weekly forecast

Run from the root of a hub checkout:

```bash
flu-hybrid forecast 2026-12-20 holmstedt-hybrid --output model-output/holmstedt-hybrid/2026-12-20-holmstedt-hybrid.csv
```

or, as the hub's GitHub Actions workflow does:

```bash
python external-model/holmstedt-hybrid/run_model.py 2026-12-20 holmstedt-hybrid --output OUT.csv
```

The reference date must be a Sunday. The command picks the packaged weights
for the reference date's season, reads the hub data through the Sunday before
the reference date, and writes the 12 rows (3 locations × 4 horizons). It
refuses to forecast if that week is missing for any location. A forecast takes
under a second.

## Commands

All commands take `--hub-root` (default: the current directory).

| Command | What it does |
|---|---|
| `flu-hybrid train --season 2026-27` | Train the five-seed ensemble on data through ISO week 39 before the season and save it to `src/flu_hybrid/weights/2026-27/`. About 30 seconds on a laptop CPU. |
| `flu-hybrid forecast REF MODEL_ID` | Write one forecast file (above). |
| `flu-hybrid backtest MODEL_ID` | Write the 33 retrospective 2025/26 files, each from its round's frozen input file. |
| `flu-hybrid forecast-range START END MODEL_ID` | Write forecast files for every Sunday from START to END. |
| `flu-hybrid holdout --year 2024` | Train on data through week 39 of 2024 and score the 2024/25 season. Used to choose settings. |
| `flu-hybrid score FOLDER... --season 2025-26` | Compare forecast folders with the hub's models and persistence: MAE, error correlations, median ensembles and epidemic phases. |

`train` and `holdout` accept model options: `--components 1|2`,
`--calendar full|season|holidays|none`, `--decoder renewal|direct`,
`--epochs`, `--seeds` and `--seed-offset`. The defaults are the submitted
configuration: one epidemic, full calendar, renewal decoder, 300 epochs, five
seeds.

## Packaged weights

`src/flu_hybrid/weights/<season>/` holds `models.pt` and `config.json`, which
records the model and training settings, the training cutoff, the number of
training windows and the PyTorch version.

| Season | Data through | Training windows | Used for |
|---|---|---|---|
| 2025-26 | 28 September 2025 | 888 | the 33 retrospective submissions |
| 2026-27 | 27 September 2026 | 1 008 | live forecasts this season |

Training is deterministic on a given platform. Retraining 2025-26 reproduces
the 33 backtest files byte for byte. A new season's weights are trained once,
after week 39, and committed:

```bash
flu-hybrid train --season 2027-28 --hub-root PATH/TO/hub
```

## Hub integration

[hub-submission/](hub-submission/) holds drafts for the hub:

- `model-metadata.yml`: the file `model-metadata/holmstedt-hybrid.yml`. Only
  the method category is still marked `TODO`. It passes the hub's validator.
- `workflow.yml`: a weekly workflow for the hub operator, adapted from the
  hub's `run-gerlee-history.yml`. It checks out this repository from
  `OskarHolmstedt/swedish-influenza-hybrid-model`, installs the CPU build of PyTorch, runs
  `run_model.py` for the latest round, validates the file and opens a pull
  request.

The hub's validator accepts all 33 backtest files, the 11 files for 2026/27
rounds so far, and the output of the workflow's call.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

The tests use a small synthetic hub. They cover the calendar features, data
loading (including that a retrospective round reads only its own input file),
the renewal decoder's properties, saving and loading weights, and the
forecast command's output format and input checks.

## Results

Mean absolute error relative to persistence (lower is better):

| | 2024/25 hold-out | 2025/26 backtest | 2026/27 so far |
|---|---|---|---|
| Hybrid, one epidemic (submitted) | 0.66 | 0.53 | 0.35 |
| Hybrid, two epidemics | 0.66 | 0.50 | 0.42 |
| GRU only, no renewal decoder | 0.82 | 0.56 | – |
| zhang-xgb, best hub model in the backtest | – | 0.51 | – |

At horizon 3 the hybrid is the most accurate model in the 2025/26 backtest
(MAE 83 cases against 92 for zhang-xgb). Adding it to the median of the six
hub models lowers the median's error. The note has the full tables,
ablations and caveats.

## Repository layout

```
src/flu_hybrid/      the package
  calendar.py        seasonal harmonics and holiday flags
  data.py            reading hub files, building training windows
  model.py           encoder, renewal decoder, training, saved ensembles
  forecast.py        hub-format forecast files
  evaluation.py      scoring against the hub's models
  cli.py             the flu-hybrid command
  weights/           trained ensembles per season
run_model.py         entry point for the hub's workflow
tests/               unit tests
hub-submission/      metadata and workflow drafts for the hub
docs/                model note (LaTeX) and its figure script
experiments/         outputs from the exploratory runs of 13 December 2026
```

`experiments/backtests-2026-12-13/` keeps the backtest files from the
variants compared in the note. Its `.pt` files come from the earlier
prototype scripts: each is a list of five state dicts, without the
`config.json` that `Ensemble.load` reads.

## Rebuilding the note

```bash
.venv/bin/pip install matplotlib
.venv/bin/python docs/make_figure.py PATH/TO/hub BACKTEST_FOLDER LIVE_FOLDER docs/forecasts-se.pdf
cd docs && latexmk -pdf model-note.tex
```

`BACKTEST_FOLDER` and `LIVE_FOLDER` are folders of forecast files, from
`flu-hybrid backtest` and `flu-hybrid forecast-range`.

## Licence

MIT. See [LICENSE](LICENSE).
