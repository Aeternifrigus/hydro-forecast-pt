import pandas as pd
import pytest

from hydro_forecast_pt.data import operations as ops


def test_catalog_and_lag():
    links = ops.Reports()
    links.feed('<a href="/de/publication/download/12445">Füllungsgrad der Speicherseen 2026</a>')
    report = ops.parse_report("21.12.2026 1818 44.7% 861 43.5% 477 38.3% 946 59.1% 4102 46.1% 829 779 94%",
                              links.links[2026])
    weekly = ops.storage_features(report)
    assert weekly.index[0] == pd.Timestamp("2026-12-27")
    assert weekly.storage_swiss.iloc[0] == 46.1
    with pytest.raises(ValueError):
        ops.parse_report("bad format", "test")


def test_bundled_storage():
    data = ops.reservoir_history(pd.Timestamp("2026-12-21"), refresh=False)
    assert len(data) == 573
    assert data.index.to_series().diff().dropna().eq(pd.Timedelta(weeks=1)).all()
    assert data[ops.REGIONS].apply(lambda s: s.between(0, 100)).all().all()


def test_gauge_quality():
    hourly = pd.DataFrame({"up_2288": 4.}, index=pd.date_range("2026-01-05", periods=144, freq="h"))
    assert ops.gauge_features(hourly).iloc[0, 0] == 4
    assert pd.isna(ops.gauge_features(hourly.iloc[:-1]).iloc[0, 0])


def test_outage_as_of_and_cancellation():
    record = dict(generationUnitEic=ops.ROR_PLANTS["amsteg"]["unit"], mRID="test",
                  publicationDateTime="2026-01-06T10:00Z", status="active",
                  timeInterval={"from": "2026-01-20T08:00Z", "to": "2026-01-21T08:00Z"})
    cancelled = dict(record, status="cancelled", publicationDateTime="2026-01-15T10:00Z")
    unknown = dict(record, generationUnitEic="other")
    ambiguous = dict(record, publicationDateTime="2026-01-06")
    rows = list(ops.notice_rows([record, cancelled, unknown, ambiguous]))
    assert len(rows) == 2
    notices = pd.DataFrame(rows, columns=ops.NOTICE_COLUMNS)
    result = ops.notice_features(notices, pd.date_range("2026-01-04", periods=3, freq="W"))
    assert result.sum(axis=1).tolist() == [0, 1, 0]
    assert result.notice_amsteg_2.iloc[1] == 1


def test_full_capacity_outage_overlap_dst_and_revision():
    record = dict(generationUnitEic=ops.ROR_PLANTS["laufenburg"]["unit"], mRID="test",
                  publicationDateTime="2026-03-20T10:00Z", status="active", availableCapacity=0,
                  unitOfMeasure="MW", timeInterval={"from": "2026-03-22T23:00Z", "to": "2026-04-06T00:00Z"})
    overlap = dict(record, mRID="other", timeInterval={"from": "2026-03-23T00:00Z", "to": "2026-03-25T00:00Z"})
    cancel = dict(record, status="cancelled", publicationDateTime="2026-03-27T10:00Z")
    cancel.pop("timeInterval")
    partial = dict(record, mRID="partial", availableCapacity=25)
    notices = pd.DataFrame(ops.notice_rows([record, overlap, cancel, partial]), columns=ops.NOTICE_COLUMNS)
    issues = pd.date_range("2026-03-15", periods=3, freq="W")
    values = ops.notice_features(notices, issues)
    assert values.shutdown_laufenburg_1.tolist() == [0, 1, 0]
    assert values.notice_laufenburg_1.tolist() == [0, 1, 1]


def test_recovery_ignores_future_outcomes():
    from hydro_forecast_pt.availability import recovery_curve
    table = pd.DataFrame({"plant_amsteg": [10, 0, 0, 0, 10, 10]}, index=pd.date_range(
        "2026-01-04", periods=6, freq="W"))
    cutoff = table.index[3]
    curve = recovery_curve(table, "plant_amsteg", cutoff, 1)
    assert curve == {1: 0.25}
    table.loc[cutoff:] = 0
    assert recovery_curve(table, "plant_amsteg", cutoff, 1) == curve
