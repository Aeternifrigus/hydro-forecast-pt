import pandas as pd

from hydro_forecast_pt.monthly_power import monthly_scores


def test_strict_monthly_threshold_and_missing_outcomes():
    dates = pd.date_range("2026-02-01", periods=4, freq="W").repeat(6)
    rows = pd.DataFrame(dict(issued=dates, target="plant", observed=100., forecast=110.))
    assert not monthly_scores(rows)["pass"].item()
    rows["forecast"] = 109.
    assert monthly_scores(rows)["pass"].item()
    assert not monthly_scores(rows.iloc[:-1])["pass"].item()
    rows["observed"] = 0.
    assert not monthly_scores(rows)["pass"].item()
