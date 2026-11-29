import numpy as np
import pandas as pd
import pytest

from hydro_forecast_pt.generation import BASE, evaluate, paired, weights_at


def history():
    dates = pd.date_range("2024-01-07", periods=80, freq="W")
    rows = pd.MultiIndex.from_product([dates, range(1, 7), BASE],
                                      names=["issued", "lead", "model"]).to_frame(index=False)
    rows["target"] = "example"
    rows["due"] = rows.issued + pd.to_timedelta(rows.lead * 7, unit="D")
    rows["observed"] = 20.
    rows["forecast"] = 22.
    return rows


def test_paired_metric_and_cutoff():
    old = history()
    new = old.assign(forecast=21.)
    frame = paired(old, new)
    cutoff = pd.Timestamp("2025-01-01")
    changed = frame.copy()
    changed.loc[changed.due >= cutoff, "observed"] = 500
    assert weights_at(frame, cutoff) == weights_at(changed, cutoff)
    _, scores, leads = evaluate(frame, [cutoff])
    assert scores.reduction_pct.iloc[0] == pytest.approx(50)
    assert len(leads) == 6
    assert np.allclose(leads.mae, 1)


def test_refuse_unmatched_dates():
    rows = history()
    with pytest.raises(ValueError, match="Unpaired"):
        paired(rows, rows.iloc[6:])


def test_deployed_blend_matches_backtest():
    from types import SimpleNamespace
    from hydro_forecast_pt.generation import GenerationBundle

    old = history()
    new = old.assign(forecast=21.)
    frame = paired(old, new)
    _, weights = weights_at(frame, pd.Timestamp("2025-01-01"))

    class Model:
        def __init__(self, rows):
            self.rows = rows

        def predict(self, table, issue, names):
            rows = self.rows
            return rows[rows.issued.isin(issue) & rows.model.isin(names)].rename(
                columns={"due": "week_end", "lead": "horizon"})

    def fitted(rows):
        return SimpleNamespace(table=rows.set_index("issued"), forecasters={"example": Model(rows)})

    model = GenerationBundle(fitted(old), fitted(new), {"example": weights},
                             {"example": dict.fromkeys(range(1, 7), 2.)})
    result = model.predict("example")
    assert len(result) == 6
    assert np.allclose(result.forecast, 21.)
    assert np.allclose(result.low, 19.)
    assert np.allclose(result.high, 23.)
