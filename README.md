# hydro-forecast-pt

The [project page](https://aeternifrigus.github.io/hydro-forecast-pt/) explains the
forecasts and their test results. It lives in `docs/` and is served by GitHub Pages
from the `main` branch. To refresh its numbers, download `generation.csv`,
`paired_forecasts.csv`, `forecasts.csv` and `monthly_scores.csv` from a release and run
`python tools/build_site.py <folder> <release tag>`.

## Latest training experiment /Swiss Hydro project

The [direct multi-horizon experiment](experiments/direct_weekly/README.md)
refits three configurations from scratch and compares them with the retained
base and meta-models. The compact model reached 27.31% mean normalized MAE.
The mix chosen using earlier outcomes reached 28.19%. Both remain experimental.
Scheduled runs include the comparison as `refit.zip` after the neural benchmark.

## Scheduled generation training

The Aeternus scraper is included in `vendor/aeternus/scraper/`. Changes there
or under `src/` on `main` start a training run.

Keep `.github/workflows` and `data/history` at the repository root. Enable Actions
and allow the workflow to write releases and issues. Keep `main` as the default branch.
The [Train workflow](.github/workflows/train.yml) runs on relevant pushes and
alternate Saturdays at 05:17 UTC. For a first run or retry use **Actions → Train → Run workflow**.

`train_generation.py` forecasts national run-of-river capacity factor and mean MW
at Rheinfelden, Laufenburg, Amsteg and Lötschen for each of the next six weeks.
Aeternus posts to the ENTSO-E transparency website’s internal JSON endpoints.
It needs no ENTSO-E API key. Open-Meteo supplies ERA5 observations and archived
GFS and ECMWF forecasts for five catchments. The scheduled job also reads the public Swiss gauge archive.
Weather features include precipitation, snow depth, temperature, estimated runoff
and snowmelt. Weeks before the forecast archive have missing forecast features.
The model never substitutes the following week's measured weather on this path.
It starts with the documented plant history, caches earlier downloads and refreshes
recent weeks on every run. Missing latest measurements stop publication.
Test fixtures are isolated from fitting.

Each successful run creates a dated GitHub release containing the fitted bundle,
weekly inputs, refreshed daily plant history, forecasts, dependency versions and
a report with an input checksum.

### Operational data

Run `python -m hydro_forecast_pt.data.operations` after installation to collect
these inputs separately into `data/raw/operations.csv` and `sources.json`.
Scheduled training calls the collector automatically and includes its source
status in each release.

- The [Swiss Federal Office of Energy archive](https://pubdb.bfe.admin.ch/de/sammlungen/energiestatistik-fuellungsgrad-der-speicherseen)
  supplies regional and national reservoir fill percentages. The scraper discovers
  annual PDFs and extracts weekly rows. A Monday reading becomes eligible the
  following Sunday. This lag approximates publication timing. Historical revisions
  may remain. Regional storage is a proxy for hydrological conditions and cannot
  establish a specific plant's dispatch plans.
- [Existenz](https://api.existenz.ch/) provides free public, non-commercial access
  to FOEN discharge history. Five main gauges and ten upstream gauges are aggregated
  to weekly means with at least 144 valid hours per gauge. Training requires
  current storage inputs and at least five recent upstream gauges.
  Missing weekly means are supplemented from validated [FOEN annual
  tables](data/history/upstream_sources.csv). Gaps in the most recent 13 weeks
  trigger a separate daily archive query. Both fallbacks require seven days.
  Existing values are preserved. See `sources.json` for added observations and
  remaining missing weeks by upstream station.
- Aeternus requests the ENTSO-E production and generation outage overview.
  The collector matches production-unit and generation-unit EIC codes separately.
  It retains the identifier and scope on accepted revisions. Conflicting IDs
  or unknown generation units cannot trigger plant closures.
  A notice must include a known unit EIC, publication timestamp, event ID,
  status and outage interval. Only the latest revision available before each
  issue is considered. Indicators mean a matching notice was observed.
  Missing notices cannot establish that the plant was available.
  An unavailable feed is recorded in the source report and omitted from fitting.
  Smaller events can fall below ENTSO-E reporting thresholds.

### Measuring the 10% goal

Each run refits the previous generation-only pipeline and a weather-enhanced
pipeline on matching monthly folds. For each target and lead, the new ensemble
averages three candidates using inverse cubed MAE weights. It uses up to 104 weeks
of outcomes known before the test month and shrinks estimates toward the
all-lead average with a weight equivalent to 26 weeks. Seasonal climatology and
persistence remain eligible. The previous selector minimizes pooled squared error.

The report measures the last 12 issue months with all six horizons matured.
For each target the reduction is 100 × (1 − ensemble MAE / previous MAE).
Each of the five targets counts equally. A regular release requires a mean
reduction strictly greater than 10% with no target deterioration. Every target
in each of the 12 months must also have normalized MAE below 10% with all
forecast cases scored. Normalized MAE is 100 × sum of absolute errors divided
by sum of absolute observations. A zero denominator cannot qualify. Otherwise the
run publishes an experimental prerelease. This is a retrospective screen.
Check `paired_forecasts.csv`, `horizons.csv` and `weights.json` before deployment.
The 80% error ranges use the same evaluation period for calibration, so their
future coverage still needs independent verification.

The backtest uses revised observations and assumes
availability at week end. Check forecast dates because publication lag and
biweekly training can leave part of the first forecast week elapsed.

For a local run with Python 3.12 in a clean virtual environment use

```bash
python -m pip install ".[dev]"
python -m pytest -q tests
python train_generation.py
```

Local outputs go to `models/generation/`. Load trusted bundles with
`joblib.load("models/generation/generation.joblib")`.

## Optional full pipeline

`retrain.py` additionally forecasts five rivers weekly and 2–3 hours ahead.
It requires external gauge and weather APIs. The existing
[report](monitoring/latest_report.md) describes that separate pipeline.
The service below requires its weekly and hourly bundles. It does not read the
`generation.joblib` produced by scheduled training.

```bash
python retrain.py
python retrain.py --list
python retrain.py --rollback
```

## API

```bash
python -m uvicorn hydro_forecast_pt.api:app --app-dir src --port 8000
```

| Endpoint | Returns |
|---|---|
| `GET /health` | Live version and age of the data |
| `GET /targets` | Targets, their models and the default model |
| `GET /forecast` | 1–6 week forecasts for every target |
| `GET /forecast/{target}?model=` | One target, such as `ror_cf`, `plant_amsteg` or `flow_aare` |
| `GET /live/{river}?model=` | River flow 2 and 3 hours ahead |
| `GET /scores` | Test scores |

Interactive docs are at `/docs`. New models are picked up without a restart.

By default only your own machine is answered. To serve others, set `HYDRO_API_KEY` to a long random value; callers send
it in the `X-API-Key` header. Use HTTPS in front of it. Each caller may make 300 requests a minute
(`HYDRO_RATE_LIMIT`). Behind a reverse proxy on the same machine every caller looks local, so always set the key there.

## Data

| Data | Source |
|---|---|
| National and per-plant output | ENTSO-E, through the Aeternus scraper in `vendor/aeternus` |
| River flow | FOEN gauges via api.existenz.ch; 1991–2018 from CAMELS-CH |
| Weather | ERA5 via open-meteo.com |
| Weather forecasts | GFS and ECMWF as issued at the time, via open-meteo.com |

Licences and details are in [`data/history`](data/history/README.md). open-meteo.com is free for non-commercial use only.

## How the full pipeline works

- Weekly models predict the difference from the normal seasonal level. Inputs are recent flow, rain, temperature, snow
  and next week's weather forecast.
- The candidates are ridge regression, a random forest, LightGBM, and a blend of the first two. For rivers, ridge learns
  from 2022 onwards and the tree models from 1991.
- The model used each month is chosen only from results already known at that time. The 80% ranges are corrected the
  same way.
- Hourly models also use gauges upstream, where changes show up first.

## Limits

- ENTSO-E widened its Swiss run-of-river reporting in January 2025, so `ror_cf` is scaled separately before and after.
- Plant outages cannot be foreseen and count as errors.
- Weekly skill varies a lot from year to year.

## Layout

| Path | Content |
|---|---|
| `train_generation.py` | Scheduled Aeternus and Open-Meteo training |
| `retrain.py` | Optional full training |
| `src/hydro_forecast_pt/` | Data clients, models, tests by month, API |
| `monitoring/` | Latest report, forecast log, alerts |
| `data/history/` | Stored history |

## Commit history

The early history was reconstructed and its commit dates were assigned afterwards.
Do not use them as evidence of when a forecast or result was produced.

## Contributors

- [Aeternifrigus](https://github.com/Aeternifrigus)
- [ncr0z](https://github.com/ncr0z)

## Licence

The code is under the [MIT License](LICENSE). Stored data keeps its own licences, listed in
[`data/history`](data/history/README.md).

## Monthly pickle archive

Each scheduled run also fits a separate NumPy benchmark using robust ridge
regression with recency weighting, seasonality, lagged output, weather and a
shutdown-duration adjustment. The archive `monthly_power.zip` contains its own
monthly scores, all predictions and one pickle per issue month. Each pickle
contains the five targets and six direct horizons. The benchmark scores are
separate from the ensemble qualification table. Incomplete months are flagged.
The current model includes the latest observations and has no test score yet.

To reproduce the benchmark with the release inputs, run this from the installed
project environment. Only load pickles from sources you trust.

```python
import pandas as pd
from hydro_forecast_pt.monthly_power import train
inputs = pd.read_csv("generation.csv", index_col=0, parse_dates=True)
train(inputs, "monthly_output")
```

## Forecasting during shutdowns

The weekly ensemble and monthly NumPy models estimate the probability of
positive generation at each of the next six leads after consecutive zero
readings. Only complete follow-up windows ending before the fit cutoff count.
Evidence is pooled across the four plants. Same-plant observations count twice.
Two prior observations use the previous estimate of lead / (lead + zero weeks).
When the estimated chance of positive output falls below half, the point
forecast is zero. Otherwise the forecast is multiplied by that chance.
Zero measurements alone cannot identify maintenance or distinguish outages
from reporting problems.

The collector writes accepted ENTSO-E revisions to `outages.json` in the
release. Each Sunday uses only notices published before local Monday midnight.
The latest revision supersedes an earlier one, including cancellations.
Only a reported zero available capacity in MW triggers the direct schedule
adjustment. The model discounts the fraction of the delivery week covered
by such notices, merging overlaps and accounting for Swiss daylight saving.
Partial outages remain indicators. Broad maintenance seasons and construction
announcements do not supply a verified shutdown interval.

The historical recovery experiment used seven zero-output spells. The scored
window contained only two spells. Results are exploratory, and cannot validate
the schedule adjustment because there were no verified dated notices locally.

## Optional gradient boosting comparison

Run `python -m hydro_forecast_pt.compare_boosting generation.csv results/gradient`
with the inputs from a release. This fits the outage-aware ridge benchmark
and two NumPy gradient tree models with squared and Huber loss. Each uses
64 depth-two trees with 32 training-quantile bins, learning rate 0.07 and a
minimum of 12 observations per leaf. Training medians fill missing predictors.
The Huber threshold is the training median absolute deviation. The comparison
also scores an equal average of the three forecasts. Monthly snapshots and
current forecasts are stored per method. This experiment leaves the scheduled
model selection unchanged.
# Experimental stacked weekly generation models

Use the hydro-github project with the included generation.csv. To reproduce
the run, install the project and run
`python -m hydro_forecast_pt.stacking generation.csv reproduced`.
To predict from trusted local snapshots, pass the extracted directory as a
pathlib.Path and the dated input DataFrame to stacking.predict_current.

The ridge, squared and huber directories hold all monthly base models.
The meta directory holds both combiners in each monthly snapshot plus the
latest forecasts and scores. The first 12 base forecast months train the
initial combiners. Each later refit uses only predictions with outcomes due
strictly before the fit cutoff. Actual future generation never enters fitting.
The weighted model learns nonnegative weights summing to one, separately by
target and lead, with a penalty for extreme weights and pooling toward
all-lead performance. The second model fits a regularized adjustment to
ridge errors from forecast disagreement, output, season and lead.

comparison.csv and horizons.csv report normalized MAE as 100 times total
absolute error divided by total absolute observed generation. The forecast
column is the weighted stack and corrected is the residual model. convex_floor
is the error from projecting the true outcome onto the range of the three
base predictions, calculated in hindsight. It is an unattainable-in-practice
diagnostic for convex averaging and does not constrain other model classes.

The scored period is November 2025 through October 2026. November 2026
is incomplete. The 1,560 matched cases reuse some target weeks at different
leads. The data were reviewed in previous experiments. Treat these results
as exploratory. Weather and plant measurements are assumed available at week end.
Upstream readings end September 2026. No historical outage notices were validated.
Project data/history/README.md describes data sources. Public noncommercial use
restrictions apply to the gauge archive and Open-Meteo free service.

## Neural generation experiments

The primary result files are seed_averaged_summary.csv, seed_averaged_comparison.csv,
seed_averaged_horizons.csv, seed_averaged_monthly.csv and forecast.csv.
The column neural_mean averages all four architectures and three fixed seeds
equally. Values are averaged before scoring. Each target has equal weight in
the summary. The diagnostic metric is 100 × sum of absolute errors divided by
sum of absolute observations. Passing requires strictly below 10% for a whole
target-month. Measurements are national capacity factor or plant MW.

Run with PyTorch on CPU after installing the project with
`python -m pip install ".[neural]"`. From the extracted experiment folder,
reproduce a single run with
`python -m hydro_forecast_pt.neural generation.csv rerun --baseline baseline.csv --seed 413`.
Repeat with 414 and 415. The first run lives at the experiment root and the
others in seed_414 and seed_415. Each method directory holds the monthly
checkpoint files and the current fit. For all three runs from a training release
use `python -m hydro_forecast_pt.neural_suite generation.csv stacking.zip results`.
Scheduled runs compare these candidates independently of primary qualification.

The backtest covers November 2025 through October 2026 with 1,560 matched
cases. November 2026 is incomplete and excluded from pooled scores. The current
fit includes observations through December 20, 2026. Historical measurements
may have revisions. Sunday measurements are assumed available at issue time.
Ten upstream series end in September 2026. The outage classifier estimates
zero output, which does not establish a maintenance cause. No verified closure
dates were supplied. This is a repeatedly examined, exploratory test window.

- tft uses a compact Temporal Fusion Transformer with static site embeddings,
  variable selection, recurrent encoding and decoding, gated residuals and
  causal attention. It predicts point values.
- lstm uses an LSTM encoder with lead-specific attention queries.
- water conserves water across modeled snow and soil stores with evaporation,
  melt and runoff. The learned generation mapping is a proxy. Catchment
  weights, hydraulic head and turbine efficiencies are not measured here.
- two_stage fits a positive-generation attention model and a separate binary
  zero-output network. The output is scaled by the estimated chance of operation.

All use the preceding 12 weekly observations, including the issue week, and
six lead weeks. Only archived week-one weather forecasts are used. Training
seasonal normals cover missing forecasts and later weeks. Scaling and
seasonality are refitted before each monthly cutoff. Each fit uses 160 AdamW
steps with batches of 96. Checkpoints require the input history to reproduce
preprocessing. With trusted checkpoints in the extracted folder use

```python
import pandas as pd
from hydro_forecast_pt.neural import replay, TARGETS
table = pd.read_csv("generation.csv", index_col=0, parse_dates=True)
print(pd.DataFrame(replay("lstm/current.pt", table), index=TARGETS, columns=range(1, 7)))
```

Data sources and usage limits are documented in the project README and
data/history/README.md. This experiment used the earlier recovery and stack
inputs, with ENTSO-E, Open-Meteo, FOEN via Existenz, and Swiss Federal Office
of Energy data. The local run used PyTorch 2.15.0 on CPU.
