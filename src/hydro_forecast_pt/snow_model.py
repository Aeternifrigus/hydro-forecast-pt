"""Simple weekly water balance of a catchment: snowpack, upper soil and groundwater."""
import numpy as np
import pandas as pd

FAST_CAPACITY, SLOW_CAPACITY, SNOW_CAPACITY = 100.0, 500.0, 1000.0  # mm
FAST_RUNOFF, SLOW_RUNOFF, PERCOLATION = 0.3, 0.02, 0.1  # share per week
MELT = 3.5  # mm per degree per day
REFREEZE = 0.1  # share of melt
EVAPORATION, EVAPORATION_BASE = 0.5, 5.0  # mm per degree per day, above this temperature


def simulate(rain_and_snow: np.ndarray, temperature: np.ndarray, snowfall: np.ndarray) -> pd.DataFrame:
    """Snow store and total runoff in mm, one row per week."""
    fast, slow, snow = FAST_CAPACITY / 2, SLOW_CAPACITY / 2, 0.0
    rows = []
    for total, degrees, fallen in zip(rain_and_snow, temperature, snowfall):
        fallen = min(fallen, total)
        snow = min(snow + fallen, SNOW_CAPACITY)
        melt = min(MELT * max(0, degrees) * 7, snow)
        snow -= melt
        if degrees < 0:
            snow += REFREEZE * melt
            melt -= REFREEZE * melt

        fast = min(fast + total - fallen + melt, FAST_CAPACITY)
        evaporation = max(0, (degrees - EVAPORATION_BASE) * EVAPORATION * 7)
        from_fast = min(evaporation, fast)
        fast -= from_fast
        slow -= min(evaporation - from_fast, slow)

        sinking = max(0, fast - 0.7 * FAST_CAPACITY) * PERCOLATION
        fast -= sinking
        slow = min(slow + sinking, SLOW_CAPACITY)
        fast_runoff, slow_runoff = fast * FAST_RUNOFF, slow * SLOW_RUNOFF
        fast -= fast_runoff
        slow -= slow_runoff
        rows.append((snow, fast_runoff + slow_runoff))
    return pd.DataFrame(rows, columns=["bucket_snow_store", "bucket_total_runoff"])
