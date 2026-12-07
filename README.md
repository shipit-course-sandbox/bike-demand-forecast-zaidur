# Bike Demand Forecast

[![CI](https://github.com/shipit-course-sandbox/bike-demand-forecast-zaidur/actions/workflows/ci.yml/badge.svg)](https://github.com/shipit-course-sandbox/bike-demand-forecast-zaidur/actions/workflows/ci.yml)
[![CD](https://github.com/shipit-course-sandbox/bike-demand-forecast-zaidur/actions/workflows/cd.yml/badge.svg)](https://github.com/shipit-course-sandbox/bike-demand-forecast-zaidur/actions/workflows/cd.yml)

Bike Demand Forecast is a small machine-learning project that forecasts how many bikes a city's bike-share will rent in
each hour, from the calendar (hour, day, month, holidays) and the weather. The bike-share team uses forecasts like this
to move bikes to the right stations before the riders arrive.

- **Model:** Poisson regression (a regression for counts) on scaled features.
- **Data:** `data/bike_hours.csv`, every hour of 2011 and 2012 in Washington, D.C.: 17,379 hours of rentals with the
  weather of each hour.
- **Headline metric:** skill, how much better the model is than the forecast anyone could make without one: "the same
  hour last week". A skill of 0.20 means the model's average miss is 20% smaller.

## How to run it

```bash
pip install -r requirements.txt
python -m pytest             # run the tests
python -m src.train          # train the model
python -m src.evaluate       # print the metrics
```

All settings live in `config.yaml`. Questions? Open an issue on GitHub.

## Project layout

| Path | What it is |
|---|---|
| `config.yaml` | All settings: data, features, model, report, quality gate |
| `src/features.py` | An hour → features (hour of a working day or a day off, month, year, holiday, weather) |
| `src/train.py` | Trains the model on the earlier hours → `artifacts/model.joblib` |
| `src/evaluate.py` | Metrics on the later hours → `metrics.json`, `forecast_vs_actual.png`, `report.md`; `--gate` checks the quality gate |
| `src/predict.py` | Forecasts one hour from the command line |
| `src/export_model.py` | Exports `model.json` for the web app |
| `web/` | The web app; `predict.js` repeats the features and the forecast in JavaScript |
| `tests/` | `pytest` tests, including a Python-vs-JavaScript parity test (needs Node.js) |
| `.github/workflows/` | `ci.yml` (tests, metrics comment, quality gate), `cd.yml` (deploy to Pages), `release.yml` (release on `v*` tags) |

## Team

- Alex (ML engineer)
- Lee Learner (@zaidur)
  Hoping to learn: how to ship models with CI/CD
  Works on: demand forecasting
  Favourite Git command: git stash

## Experiment log

- Baseline: alpha 1.0, five feature groups, skill 0.1969.
- Tried alpha 10: skill 0.1738, worse than the baseline.
- Tried without the holiday group: skill 0.1881, a little worse.
- Tried alpha 3.0: skill 0.2004, slightly better than the baseline.
- Tried without the month for a simpler model.

## How CI/CD works

1. **Pull request → CI:** tests, train, evaluate, a comment with the metrics on the PR, then the **quality gate**: the job fails if the skill is below `quality_gate.min_skill`.
2. **Merge to `main` → CD:** train, export `model.json`, deploy `web/` to GitHub Pages.
3. **Tag `v*` → Release:** a GitHub Release with `model.json` and `metrics.json` attached.
4. **Rollback:** Actions → CD → *Run workflow* → enter an older tag (for example `v1.0`).
