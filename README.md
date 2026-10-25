# Swiss hydropower forecast

Forecasts, from real measurements only:

- **1–6 weeks ahead:** national run-of-river output, the output of four plants (Rheinfelden, Laufenburg, Amsteg,
  Lötschen), and the flow of the Rhine, Aare, Rhône, Inn and Ticino.
- **2–3 hours ahead:** the flow of the same five rivers, from live gauges.

The models retrain themselves on GitHub every two weeks. No API keys are needed.

**Results:** [`monitoring/latest_report.md`](monitoring/latest_report.md), rewritten by every training run.

## Start the worker

Upload the project to a GitHub repository whose main branch is called `main`. The first training starts by itself, and
then runs every second Saturday. To run it at any time: **Actions → Train → Run workflow**.

Each run ([`train.yml`](.github/workflows/train.yml)):

1. downloads new data and checks it;
2. compares earlier forecasts with what happened since;
3. tests every model month by month, always training on earlier data only;
4. retrains on everything and checks the new forecasts;
5. publishes the models under **Releases** and commits the report, the forecast log and the new data.

If the run fails, a check fails or live errors grow well beyond the tested ones, it opens a GitHub issue. After a
failure the previous models stay published.

## Run it yourself

Needs Python 3.15 for the pinned versions.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt

python retrain.py                 # download, test, train, deploy
python retrain.py --list          # saved versions
python retrain.py --rollback      # return to the previous version
python -m pytest                  # tests
python benchmark.py               # training time and API latency
```

To use models trained by the worker, download `current.joblib` and `hourly.joblib` from the `models-latest` release
into `models/`. Only load model files you trust: loading one can run code.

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

## How the forecasts work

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
| `retrain.py` | The training run |
| `src/hydro_forecast_pt/` | Data clients, models, tests by month, API |
| `monitoring/` | Latest report, forecast log, alerts |
| `data/history/` | Stored history |

## Licence

The code is under the [MIT License](LICENSE). Stored data keeps its own licences, listed in
[`data/history`](data/history/README.md).
