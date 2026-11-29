import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from hydro_forecast_pt.neural import METHODS, TARGETS, fit, infer, prepare, raw_inputs, water_step
from hydro_forecast_pt.constants import UPSTREAM_GAUGES


def test_water_mass_balance():
    snow = torch.tensor([0., 40., 5.])
    soil = torch.tensor([4., 1., 12.])
    temp = torch.tensor([-5., 8., 0.])
    rain = torch.tensor([9., 7., 13.])
    params = torch.ones(3, 4)*0.4
    next_snow, next_soil, flow = water_step(snow, soil, rain, temp, params)
    evap = torch.minimum(soil+rain+snow-next_snow, temp.relu()*params[:, 1])
    torch.testing.assert_close(next_snow+next_soil+flow+evap, snow+soil+rain)
    assert min(next_snow.min(), next_soil.min(), flow.min()) >= 0


@pytest.mark.parametrize("method", METHODS)
def test_future_mutation(method):
    torch.set_num_threads(1)
    dates = pd.date_range("2020-01-05", periods=130, freq="W")
    columns = TARGETS + [f"{r}_{c}" for r in UPSTREAM_GAUGES for c in (
        "precipitation_mm", "temperature_c", "bucket_snow_store", "bucket_total_runoff",
        "forecast_rain", "forecast_temp", "snow_depth_cm")]
    table = pd.DataFrame(np.random.default_rng(42).uniform(1, 4, (len(dates), len(columns))),
                         index=dates, columns=columns)
    cutoff = dates[105]
    first = prepare(raw_inputs(table), dates, cutoff)
    table.loc[dates[111]:] *= 100
    changed = prepare(raw_inputs(table), dates, cutoff)
    mask = first[8] <= 110
    for a, b in zip(first, changed):
        torch.testing.assert_close(a[mask], b[mask], equal_nan=True)
    assert torch.isnan(first[6][first[8] == 104]).all()
    model = fit(method, first, steps=2)
    a, _ = infer(model, first, first[8] == 110)
    b, _ = infer(model, changed, changed[8] == 110)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (5, 6)
