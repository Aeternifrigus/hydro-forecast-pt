import numpy as np
import pandas as pd

from hydro_forecast_pt.stacking import BASE, TARGETS, combine, corrected, fit_meta


def test_meta_ignores_outcomes_at_or_after_cutoff():
    rows = pd.MultiIndex.from_product(
        [TARGETS, pd.date_range("2023-01-01", periods=48, freq="W"), range(1, 7)],
        names=["target", "issued", "lead"]).to_frame(index=False)
    rows["due"] = rows.issued + pd.to_timedelta(7 * rows.lead, unit="D")
    rows["observed"] = 20.
    rows[BASE] = [17., 21., 24.]
    cutoff = rows.due.iloc[180]
    before = fit_meta(rows, cutoff)
    rows.loc[rows.due >= cutoff, ["observed", *BASE]] = 900.
    after = fit_meta(rows, cutoff)
    assert pd.Timestamp(after["last_label"]) < cutoff
    assert len(before["weights"]) == 30
    for key, w in before["weights"].items():
        assert (w >= 0).all() and np.isclose(w.sum(), 1)
        np.testing.assert_array_equal(w, after["weights"][key])
    np.testing.assert_allclose(corrected(before, rows), corrected(after, rows))
    rows[BASE] = 0.
    assert not corrected(before, rows).any()
    assert not combine(before, rows).any()
