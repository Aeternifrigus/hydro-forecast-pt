import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from hydro_forecast_pt.refit import CONFIGS, TARGETS, mix, select_weights, design, raw_inputs
from hydro_forecast_pt.constants import UPSTREAM_GAUGES


def test_frozen_selection_excludes_unresolved_labels():
    idx = pd.MultiIndex.from_product([TARGETS, pd.date_range("2024-01-07", periods=75, freq="W"), range(1, 7)],
                                     names=["target", "issued", "lead"])
    rows = idx.to_frame(index=False)
    rows["due"] = rows.issued + pd.to_timedelta(rows.lead*7, unit="D")
    cutoff = pd.Timestamp("2025-01-01")
    rows["observed"] = 20.
    rows[list(CONFIGS)] = [21., 19., 23.]
    original = select_weights(rows, cutoff)
    assert (original.last_outcome < cutoff).all()
    assert np.allclose(original[list(CONFIGS)].sum(axis=1), 1)
    assert np.allclose(mix(rows, original), mix(rows[::-1], original)[::-1])
    rows.loc[rows.due >= cutoff, ["observed", *CONFIGS]] = 900.
    pd.testing.assert_frame_equal(original, select_weights(rows, cutoff))


def test_refit_is_causal():
    dates = pd.date_range("2021-01-03", periods=150, freq="W")
    cols = TARGETS + [f"{r}_{c}" for r in UPSTREAM_GAUGES for c in (
        "precipitation_mm", "temperature_c", "bucket_snow_store", "bucket_total_runoff",
        "forecast_rain", "forecast_temp", "snow_depth_cm")]
    table = pd.DataFrame(np.random.default_rng(16).uniform(1, 4, (150, len(cols))), index=dates, columns=cols)
    table.loc[dates[110:115], "plant_amsteg"] = 0.
    before = design(table, raw_inputs(table), dates[112])
    table.loc[dates[112]:] *= 19
    after = design(table, raw_inputs(table), dates[112])
    mask = before[5] < 112
    for a, b in zip(before, after):
        torch.testing.assert_close(a[mask], b[mask], equal_nan=True)
    assert torch.isnan(before[3][before[5] == 111]).all()
