# Stored history

| File | Content | Source |
|---|---|---|
| `river_daily.parquet` | Daily flow, 1991–2018 | [CAMELS-CH](https://doi.org/10.5281/zenodo.15025258), CC BY 4.0 (FOEN gauges), unchanged apart from selecting five gauges |
| | Daily flow, 2019–2021 | FOEN gauges via api.existenz.ch |
| `weather_daily.parquet` | Daily weather, 1991–2021 | ERA5 via open-meteo.com, CC BY 4.0 |
| `plants_daily.parquet` | Daily mean MW of four run-of-river plants, from 2016 | ENTSO-E, through the Aeternus scraper |
| `weather_forecasts.parquet` | Next-week rain and temperature as forecast each Sunday, from 2024 | GFS and ECMWF via open-meteo.com, CC BY 4.0 |

The first two never change. The optional full pipeline extends the other two. Scheduled training refreshes separate copies of plant history and archived weather forecasts and publishes them with the model.

## Reservoir history

`reservoirs.csv` contains 573 weekly Monday readings from January 2016 through
21 December 2026. Percentages for Valais, Graubünden, Ticino, the rest of the
country and Switzerland were extracted from the [Swiss Federal Office of Energy
weekly reports](https://www.bfe.admin.ch/de/fuellungsgrad-speicherseen).
The source column links each row to its original annual PDF.

## Supplemental discharge observations

The Swiss Federal Office for the Environment (FOEN) publishes annual daily
discharge tables. See [Rhein at Neuhausen, 2021](https://www.hydrodaten.admin.ch/documents/Jahrestabellen/2288Q_21.pdf)
for an example. Each source and accepted day count is listed in
[upstream_sources.csv](upstream_sources.csv). The 38 source tables contribute
1,975 means in [upstream_weekly.csv](upstream_weekly.csv), including overlaps.
Values are in cubic metres per second. Weeks require seven daily values.
Calendar months must be complete and agree with the printed monthly average
within the larger of 0.55 cubic metres per second and 1.2 percent. The FOEN
daily tables can incorporate retrospective revisions. They are historical
measurements and do not establish original publication times.

Refresh a selected range of completed years with
`python -m hydro_forecast_pt.data.discharge 2018 2025 refreshed.csv`.
The parser skips unavailable or unsupported PDF layouts. The output preserves
prior archive values. Inspect skipped reports and the new rows before replacing
the bundled file.

[rhine_reference.csv](rhine_reference.csv) contains separate readings from the
Rheinfelden discharge column of the 573 Swiss Federal Office of Energy reports
identified by Monday in reservoirs.csv. Each actual reading was checked against
the report's percentage of long-run discharge. These are for cross-checks only.
They neither replace the upstream weekly series nor identify outages.

## Production and generation identifiers

The operational collector checks the [ENTSO-E 2026 production-unit register](https://transparency.entsoe.eu/generation/installed/perUnit?appState=%7B%22sa%22%3A%5B%22BZN%7C10YCH-SWISSGRIDZ%22%5D%2C%22st%22%3A%22BZN%22%2C%22mm%22%3Atrue%2C%22ma%22%3Afalse%2C%22sp%22%3A%22HALF%22%2C%22dt%22%3A%22TABLE%22%2C%22df%22%3A%222026%22%2C%22tz%22%3A%22CET%22%7D)
for the mapping recorded in the source code. Production EIC codes are
12W-0000000080-7 (Rheinfelden), 12W-0000001690-4 (Laufenburg),
12W-0000000849-U (Amsteg) and 12W-0000000797-L (Lötschen).
These are separate from the generation unit identifiers used for metered MW.
