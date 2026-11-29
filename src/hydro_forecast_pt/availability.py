"""Estimate zero-output persistence without assuming the reason for a shutdown."""
import numpy as np
import pandas as pd

from .constants import ROR_PLANTS


def zero_age(series):
    zero = series.eq(0)
    return zero.groupby((~zero).cumsum()).cumsum()


def recovery_curve(table, target, cutoff, horizon):
    """Conditional probability of positive output, with partial pooling across plants.

    One observation per age per spell. Require complete follow-up including
    intervening weeks, so missing values and censored tails never count as restarts.
    """
    if target == "ror_cf":
        return {}
    counts = {}
    for plant in ROR_PLANTS:
        name = "plant_" + plant
        if name not in table:
            continue
        past = table.loc[table.index < cutoff, name]
        age = zero_age(past).to_numpy()
        y = past.to_numpy()
        for i in np.flatnonzero(age):
            future = y[i+1:i+1+horizon]
            if len(future) != horizon or not np.isfinite(future).all():
                continue
            weight = 2 if name == target else 1
            restarts, total = counts.get(int(age[i]), (0, 0))
            counts[int(age[i])] = (restarts + weight * int(future[-1] > 0), total + weight)
    # Two prior observations at the former duration-based estimate.
    return {age: (yes + 2 * horizon / (horizon + age)) / (total + 2)
            for age, (yes, total) in counts.items()}


def adjustment(duration, horizon, curve):
    """Use zero when continued inactivity is more likely, otherwise scale by restart chance."""
    prior = horizon / (horizon + duration)
    chance = np.array([curve.get(int(age), p) for age, p in zip(duration, prior)])
    return np.where((duration > 0) & (chance < 0.5), 0., chance)


def adjust_rows(rows, target, table, cutoff):
    """Apply identical as-of rules in the ensemble backtest and at inference."""
    if target == "ror_cf" or target not in table:
        return
    ages = zero_age(table[target])
    for h in range(1, 7):
        mask = rows.lead == h
        age = ages.loc[rows.loc[mask, "issued"]].to_numpy()
        curve = recovery_curve(table, target, cutoff, h)
        factor = adjustment(age, h, curve)
        key = f"shutdown_{target[6:]}_{h}"
        if key in table:
            factor *= 1 - table.loc[rows.loc[mask, "issued"], key].to_numpy()
        rows.loc[mask, "forecast"] *= factor
