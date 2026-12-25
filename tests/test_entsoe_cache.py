"""Offline regression tests for the weekly cache and the scraper's Excel export."""
import os

import pandas as pd
import pytest

from hydro_forecast_pt.data import entsoe_client as ec


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "_load_scraper_class", lambda: object)
    client = ec.EntsoeClient(cache_dir=tmp_path)
    client.hours, client.requests = 168, 0

    def request(start, end):
        client.requests += 1
        points = {str(i): ["100"] for i in range(client.hours)}
        return {"instanceList": [{
            "businessDimensionMap": {"PRODUCTION_TYPE": "B11"},
            "curveData": {"periodList": [{
                "timeInterval": {"from": start.isoformat()}, "resolution": "PT1H", "pointMap": points}]},
        }]}

    monkeypatch.setattr(client, "_request", request)
    return client


def test_recent_week_is_not_cached(client):
    monday = pd.Timestamp.now(tz=ec.LOCAL_TZ).normalize() - pd.Timedelta(days=7)
    client._week(monday)
    client._week(monday)
    assert client.requests == 2
    assert not list(client.cache_dir.iterdir())


def test_file_saved_before_the_week_settled_is_replaced(client):
    monday = pd.Timestamp("2024-06-03", tz=ec.LOCAL_TZ)
    client.hours = 90
    assert len(client._week(monday)) == 90
    early = (monday + pd.Timedelta(days=4)).timestamp()
    os.utime(client.cache_dir / "2024-06-03.parquet", (early, early))
    client.hours = 168
    assert len(client._week(monday)) == 168
    assert len(client._week(monday)) == 168
    assert client.requests == 2


@pytest.mark.parametrize("path", ["output.xlsx", "new/folder/output.xlsx"])
def test_excel_export_creates_only_named_folders(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    scraper = ec._load_scraper_class()
    data = {"instanceList": [{"curveData": {
        "pointAttributeVariabilityMap": {"LOAD": "x"},
        "periodList": [{"resolution": "PT60M", "timeInterval": {"from": "2026-01-01T00:00:00Z"},
                        "pointMap": {"0": ["1"]}}]}}]}
    scraper.export_to_excel(scraper.__new__(scraper), data, path)
    assert (tmp_path / path).exists()
