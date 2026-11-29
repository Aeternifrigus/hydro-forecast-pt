import numpy as np
import pandas as pd
import pytest

from hydro_forecast_pt.boosting import fit_boosted, predict_boosted


@pytest.mark.parametrize("loss", ["squared", "huber"])
def test_cutoff_and_missing_values(loss):
    dates = pd.date_range("2020-01-05", periods=150, freq="W")
    x = pd.DataFrame({"x": np.arange(150), "missing": np.nan}, index=dates)
    x.loc[dates[::9], "x"] = np.nan
    y = pd.Series(np.sin(np.arange(150) / 12) + 2, index=dates)
    cutoff = dates[120]
    first = fit_boosted(x, y, cutoff, 6, loss)
    x.loc[cutoff:] = 1e5
    y.loc[cutoff:] = 1e5
    second = fit_boosted(x, y, cutoff, 6, loss)
    assert first["columns"] == ["x"]
    assert first["last_label"] == str(dates[119].date())
    assert first["trees"] == second["trees"]
    assert np.isfinite(predict_boosted(first, x[first["columns"]])).all()
