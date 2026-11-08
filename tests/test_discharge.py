import calendar

import numpy as np
import pandas as pd
import pytest

from hydro_forecast_pt.data.discharge import annual_daily, supplement, weekly
from hydro_forecast_pt.data.operations import PRODUCTION_UNITS, notice_rows


def test_discharge_month_validation_and_leap_day():
    lines = ["Abfluss 2288 2024"]
    for day in range(1, 32):
        cols = [str(m) for m in range(1, 13) if calendar.monthrange(2024, m)[1] >= day]
        lines.append(" ".join([str(day), *cols, str(day)]))
    lines += ["Monatsmittel", "1 + 2 3 4 5 6 7 8 9 10 11 99 m³/s"]
    daily = annual_daily("\n".join(lines), "2288", 2024)
    assert daily.loc["2024-02-29"] == 2
    assert daily.index.max().month == 11
    with pytest.raises(ValueError):
        annual_daily("\n".join(lines), "2044", 2024)


def test_no_imputation_or_overwriting(tmp_path):
    days = pd.date_range("2025-01-06", periods=21)
    daily = pd.DataFrame({"up_2288": 4.}, index=days)
    daily.iloc[0, 0] = np.nan
    recovered = weekly(daily)
    assert pd.isna(recovered.iloc[0, 0])
    path = tmp_path / "flows.csv"
    recovered.to_csv(path, index_label="week_end")
    primary = pd.DataFrame({"up_2288": [np.nan, 7., np.nan]}, index=recovered.index)
    output = supplement(primary, primary.index, path)
    assert pd.isna(output.iloc[0, 0])
    assert output.iloc[1:, 0].tolist() == [7., 4.]


@pytest.mark.parametrize("eic,plant", PRODUCTION_UNITS.items())
def test_plant_level_notice(eic, plant):
    record = dict(productionUnitEic=eic, status="active", mRID="event",
                  startDate="2026-03-04T00:00Z", endDate="2026-03-10T00:00Z",
                  publicationDate="2026-03-03T00:00Z", availableCapacity=0, unitOfMeasure="MW")
    notice, = notice_rows([record])
    assert notice[0] == plant and notice[-2:] == ("production", eic)
    assert not list(notice_rows([dict(record, generationUnitEic="unknown-turbine")]))


def test_scheduled_sources_preserve_primary_and_fill_daily_gaps(monkeypatch):
    from hydro_forecast_pt.data import operations as ops
    end = pd.Timestamp("2026-12-21")
    weeks = pd.date_range(end-pd.Timedelta(days=1), periods=1, freq="W")
    hours = pd.date_range(end-pd.Timedelta(days=7), periods=168, freq="h")
    days = hours[::24]
    up = ["up_2288", "up_2044", "up_2063", "up_2155", "up_2029"]
    hourly = pd.DataFrame(1., index=hours, columns=up)
    hourly["up_2155"] = np.nan
    monkeypatch.setattr(ops.RiverClient, "fetch_hourly", lambda *args: hourly)
    monkeypatch.setattr(ops.RiverClient, "upstream_daily", lambda *args: pd.DataFrame(3., index=days, columns=up))
    monkeypatch.setattr(pd, "read_parquet", lambda *args: pd.DataFrame({"aare": 5.}, index=days))
    history = ops.reservoir_history(end, refresh=False)
    monkeypatch.setattr(ops, "reservoir_history", lambda *args, **kwargs: history)
    monkeypatch.setattr(ops, "outages", lambda *args: pd.DataFrame(columns=ops.NOTICE_COLUMNS))
    result, audit = ops.collect(pd.DataFrame(index=weeks), end, None)
    assert result.up_2288.iloc[0] == 1
    assert result.up_2155.iloc[0] == 3
    assert audit["recent_daily_weeks_added"] == 1
