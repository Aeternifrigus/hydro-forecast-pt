"""Paired generation backtests and deployable horizon-specific ensembles."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .availability import adjust_rows

KEYS = ["target", "issued", "lead"]
BASE = ["ridge", "random_forest", "lightgbm", "blend", "climatology", "persistence"]
WEATHER = ["weather_" + m for m in BASE[:4]]


def paired(power, weather):
    """Align the same observed outcomes before measuring any differences."""
    def wide(rows, names):
        return rows.pivot(index=KEYS, columns="model", values="forecast")[names]

    old = wide(power, BASE)
    new = wide(weather, BASE[:4]).add_prefix("weather_")
    if not old.index.equals(new.index):
        raise ValueError("Unpaired forecast dates")
    frame = old.join(new)
    for rows in (power, weather):
        labels = rows[KEYS + ["due", "observed"]].drop_duplicates().set_index(KEYS)
        if not labels.index.is_unique:
            raise ValueError("Conflicting outcomes")
        if rows is power:
            reference = labels.sort_index()
        elif not reference.equals(labels.sort_index()):
            raise ValueError("Different backtest observations")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Incomplete paired predictions")
    return frame.join(reference).reset_index()


def weights_at(frame, cutoff):
    """Shrink horizon MAEs toward pooled MAEs, then average the strongest candidates."""
    known = frame.loc[frame.due < cutoff]
    names = BASE + WEATHER
    errors = known[names].sub(known.observed, axis=0)
    # Reproduce the prior selector using all known squared errors.
    previous = errors[BASE].pow(2).mean().idxmin()
    recent = errors.loc[known.due >= cutoff - pd.Timedelta(weeks=104)].abs()
    pooled = recent.mean()
    weights = {}
    for lead in range(1, 7):
        sample = recent.loc[known.loc[recent.index, "lead"] == lead]
        if sample.empty:
            raise ValueError("Insufficient selection history")
        score = (sample.sum() + 26 * pooled) / (len(sample) + 26)
        strongest = score.nsmallest(3).clip(lower=1e-8).pow(-3)
        weights[lead] = (strongest / strongest.sum()).to_dict()
    return previous, weights


def combine(rows, weights):
    values = np.zeros(len(rows))
    for lead, group in weights.items():
        mask = rows.lead == lead
        values[mask] = rows.loc[mask, list(group)].to_numpy() @ np.array(list(group.values()))
    return values


def evaluate(frame, reported, inputs=None):
    parts = []
    for target, history in frame.groupby("target"):
        for month in reported:
            previous, weights = weights_at(history, month)
            rows = history.loc[history.issued.dt.to_period("M") == month.to_period("M")]
            part = rows[KEYS + ["observed", "due"]].copy()
            part["previous"] = rows[previous]
            part["forecast"] = combine(rows, weights)
            if inputs is not None:
                adjust_rows(part, target, inputs, month)
            parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result["old_mae"] = (result.previous - result.observed).abs()
    result["new_mae"] = (result.forecast - result.observed).abs()

    def summary(keys):
        scores = result.groupby(keys).agg(n=("observed", "size"), previous_mae=("old_mae", "mean"),
                                          mae=("new_mae", "mean")).reset_index()
        if (scores.previous_mae <= 0).any():
            raise ValueError("Relative improvement undefined")
        scores["reduction_pct"] = 100 * (1 - scores.mae / scores.previous_mae)
        return scores

    return result, summary(["target"]), summary(["target", "lead"])


@dataclass
class GenerationBundle:
    power: object
    weather: object
    weights: dict
    radii: dict

    def predict(self, target):
        def predictions(bundle, names):
            table = bundle.table
            raw = bundle.forecasters[target].predict(table, table.index[-1:], names)
            return raw.pivot(index=["issued", "week_end", "horizon"], columns="model", values="forecast")

        old = predictions(self.power, BASE)
        new = predictions(self.weather, BASE[:4]).add_prefix("weather_")
        rows = old.join(new).reset_index().rename(columns={"horizon": "lead"})
        rows["forecast"] = combine(rows, self.weights[target])
        table = self.weather.table
        adjust_rows(rows, target, table, table.index[-1] + pd.Timedelta(days=1))
        radius = rows.lead.map(self.radii[target])
        rows["low"] = (rows.forecast - radius).clip(lower=0)
        rows["high"] = rows.forecast + radius
        rows["target"] = target
        rows["model"] = "ensemble"
        return rows[["target", "model", "issued", "week_end", "lead", "forecast", "low", "high"]].rename(
            columns={"lead": "horizon"})
