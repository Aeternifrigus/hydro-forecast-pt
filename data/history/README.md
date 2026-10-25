# Stored history

| File | Content | Source |
|---|---|---|
| `river_daily.parquet` | Daily flow, 1991–2018 | [CAMELS-CH](https://doi.org/10.5281/zenodo.15025258), CC BY 4.0 (FOEN gauges), unchanged apart from selecting five gauges |
| | Daily flow, 2019–2021 | FOEN gauges via api.existenz.ch |
| `weather_daily.parquet` | Daily weather, 1991–2021 | ERA5 via open-meteo.com, CC BY 4.0 |
| `plants_daily.parquet` | Daily mean MW of four run-of-river plants, from 2016 | ENTSO-E, through the Aeternus scraper |
| `weather_forecasts.parquet` | Next-week rain and temperature as forecast each Sunday, from 2024 | GFS and ECMWF via open-meteo.com, CC BY 4.0 |

The first two never change. Each training run extends the other two.
