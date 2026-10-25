# Retraining 2026-12-25

Deployed: all checks passed.

## Live accuracy since the last versions

Nothing to compare yet.

## How to read the tests

Each month was forecast by models trained only on earlier data, and the model used was
chosen only from earlier results. skill_never_retrained uses the same model types fitted
once, before the first test month. Coverage of the 80% range is shown before (coverage_raw)
and after calibration.

error_pct is the mean absolute error as a share of the mean observed value.

## 1-6 weeks ahead

Skill is measured against climatology.

| target | n | error_pct | skill | skill_never_retrained | coverage_raw | coverage |
|---|---|---|---|---|---|---|
| flow_aare | 306 | 40.957 | 0.524 | 0.429 | 0.631 | 0.680 |
| flow_inn | 306 | 29.427 | 0.662 | 0.663 | 0.631 | 0.732 |
| flow_rhine | 306 | 26.464 | 0.849 | 0.843 | 0.412 | 0.592 |
| flow_rhone | 306 | 22.088 | 0.378 | 0.365 | 0.817 | 0.840 |
| flow_ticino | 306 | 34.350 | 0.727 | 0.724 | 0.627 | 0.722 |
| plant_amsteg | 306 | 23.282 | 0.549 | 0.518 | 0.739 | 0.732 |
| plant_laufenburg | 306 | 52.584 | -0.034 | -0.009 | 0.680 | 0.739 |
| plant_loetschen | 306 | 21.996 | 0.120 | 0.138 | 0.879 | 0.879 |
| plant_rheinfelden | 306 | 31.033 | 0.063 | 0.032 | 0.719 | 0.873 |
| ror_cf | 306 | 18.687 | 0.373 | 0.391 | 0.742 | 0.755 |

### Skill by month

| month | ror_cf | plant_rheinfelden | plant_laufenburg | plant_amsteg | plant_loetschen | flow_rhine | flow_aare | flow_rhone | flow_inn | flow_ticino |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025-12 | 0.59 | -0.05 | 0.33 | 0.07 | -0.22 | 0.86 | 0.83 | 0.72 | -1.76 | -0.51 |
| 2026-01 | 0.60 | -0.16 | 0.46 | 0.79 | 0.31 | 0.64 | 0.39 | 0.01 | 0.74 | -0.69 |
| 2026-02 | 0.19 | 0.25 | 0.49 | 0.72 | 0.44 | -0.96 | 0.02 | 0.14 | 0.98 | -0.98 |
| 2026-03 | 0.19 | 0.46 | -0.14 | -0.04 | -0.49 | 0.34 | -1.61 | -0.31 | 0.62 | 0.56 |
| 2026-04 | 0.41 | 0.10 | 0.06 | 0.15 | -0.09 | 0.86 | 0.02 | 0.29 | 0.50 | 0.38 |
| 2026-05 | 0.36 | -0.11 | 0.43 | 0.46 | 0.10 | 0.94 | 0.36 | 0.30 | 0.68 | 0.45 |
| 2026-06 | 0.20 | -0.39 | -0.18 | 0.39 | 0.38 | 0.81 | 0.39 | 0.68 | 0.76 | 0.66 |
| 2026-07 | 0.40 | -0.28 | -3.86 | 0.61 | 0.12 | 0.81 | 0.65 | 0.45 | 0.64 | 0.71 |
| 2026-08 | 0.49 | -0.00 | -2.12 | 0.77 | 0.16 | 0.84 | 0.71 | 0.70 | 0.44 | 0.78 |
| 2026-09 | 0.68 | 0.52 | -0.49 | 0.91 | 0.16 | 0.90 | 0.77 | 0.87 | 0.91 | 0.88 |
| 2026-10 | 0.25 | 0.28 | 0.30 | 0.93 | 0.42 | 0.95 | 0.75 | 0.07 | 0.95 | 0.88 |
| 2026-11 | -0.07 | -0.11 | 0.02 | 0.93 | -0.05 | 0.92 | 0.67 | -1.25 | 0.17 | 0.92 |

### Model used each month

| month | ror_cf | plant_rheinfelden | plant_laufenburg | plant_amsteg | plant_loetschen | flow_rhine | flow_aare | flow_rhone | flow_inn | flow_ticino |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025-12 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-01 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-02 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-03 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-04 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-05 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-06 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-07 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-08 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-09 | blend | ridge | blend | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-10 | blend | ridge | random_forest | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |
| 2026-11 | blend | ridge | random_forest | ridge | random_forest | lightgbm | blend | random_forest | lightgbm | lightgbm |

## River flow 2-3 hours ahead

Skill is measured against persistence.

| target | n | error_pct | skill | skill_never_retrained | coverage_raw | coverage |
|---|---|---|---|---|---|---|
| aare | 17483 | 1.911 | 0.633 | 0.619 | 0.746 | 0.790 |
| inn | 17483 | 2.995 | 0.643 | 0.649 | 0.768 | 0.808 |
| rhine | 17483 | 1.304 | 0.588 | 0.567 | 0.797 | 0.796 |
| rhone | 17483 | 8.195 | 0.740 | 0.735 | 0.772 | 0.804 |
| ticino | 17417 | 14.587 | 0.790 | 0.787 | 0.776 | 0.792 |

### Skill by month

| month | rhine | aare | rhone | inn | ticino |
|---|---|---|---|---|---|
| 2025-12 | 0.71 | 0.74 | 0.71 | -0.00 | 0.83 |
| 2026-01 | 0.57 | 0.67 | 0.74 | -0.05 | 0.78 |
| 2026-02 | 0.73 | 0.62 | 0.62 | 0.00 | 0.80 |
| 2026-03 | 0.59 | 0.69 | 0.39 | 0.00 | 0.83 |
| 2026-04 | 0.69 | 0.82 | 0.16 | 0.00 | 0.87 |
| 2026-05 | 0.60 | 0.68 | 0.31 | 0.64 | 0.79 |
| 2026-06 | 0.29 | 0.69 | 0.69 | 0.67 | 0.78 |
| 2026-07 | 0.44 | 0.48 | 0.84 | 0.48 | 0.76 |
| 2026-08 | 0.64 | 0.70 | 0.83 | 0.74 | 0.59 |
| 2026-09 | 0.07 | 0.70 | 0.81 | 0.35 | 0.79 |
| 2026-10 | 0.49 | 0.64 | 0.77 | 0.29 | 0.77 |
| 2026-11 | 0.71 | 0.48 | 0.72 | 0.03 | 0.70 |

### Model used each month

| month | rhine | aare | rhone | inn | ticino |
|---|---|---|---|---|---|
| 2025-12 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-01 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-02 | lightgbm | lightgbm | lightgbm | persistence | lightgbm |
| 2026-03 | lightgbm | lightgbm | lightgbm | persistence | lightgbm |
| 2026-04 | lightgbm | lightgbm | lightgbm | persistence | lightgbm |
| 2026-05 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-06 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-07 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-08 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-09 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-10 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
| 2026-11 | lightgbm | lightgbm | lightgbm | lightgbm | lightgbm |
