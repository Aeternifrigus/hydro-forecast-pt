# Direct six-week forecasts

The compact model reached 27.315% average normalized MAE on the 1,560 matched
cases from November 2025 through October 2026. The prior neural average was
28.512%. The compact model reduced error at four targets, including Laufenburg
from 45.17% to 38.82%, and increased it at Lötschen from 22.13% to 24.46%.
Only one of its 60 target-months cleared 10%. The compact configuration is
an exploratory candidate chosen after seeing this comparison.

The mix selected using the earlier year reached 28.191%. Its difference from
the previous neural average was −0.321 percentage points. A paired circular
eight-week block bootstrap gave a descriptive 95% interval of −1.94 to +0.88
percentage points. It includes zero. This single year has been used in prior
experiments, so evaluate prospectively before replacing a production model.

## Reproduction

Install the neural dependencies using `python -m pip install ".[neural]"`.
From the folder with the archived generation.csv and reference.csv, run

```bash
python -m hydro_forecast_pt.refit generation.csv rerun --reference reference.csv
```

The reference is the previous three-seed neural suite's
`seed_averaged_predictions.csv` on identical weekly inputs. The local run used
CPU PyTorch, observations through 20 December 2026, historical FOEN additions,
and no verified maintenance notices. Upstream readings end in September 2026.
Observation revisions and the assumption of immediate week-end availability
can affect scores.

Each fit predicts six leads jointly from recent levels, four- and twelve-week
averages, seasonal deviations, site identity and forecast weather. A decaying
persistence forecast around the seasonal baseline anchors the predictions.
Training samples balance the five sites and favor more recent observations.
Inputs and target labels for training end before the monthly cutoff. Later
Sunday forecasts in a test month use the latest observed inputs for that issue.

| Model | Width | Dropout | Recency half-life in weeks | Updates | Loss |
|---|---:|---:|---:|---:|---|
| compact | 24 | 20% | 260 | 100 | MAE |
| recent | 48 | 30% | 78 | 140 | MAE |
| smooth | 32 | 15% | 156 | 120 | Smooth L1 |

Every configuration starts from scratch with seeds 413, 414 and 415. Each of
26 checkpoint files holds nine fits. The first 12 issue months, starting
November 2024, provide validation predictions. Only outcomes due before
1 November 2025 inform the selected weights. These weights are held fixed
across the 12 scored months and the unscored November 2026 and current fits.
The models themselves refit each month using newly observed outcomes.

The comparison and horizon tables use 100 × total absolute error divided by
total absolute observed generation. The summary averages the five target
percentages equally. The MAE table reports capacity-factor units for ror_cf and
MW for the four plants. The weights table includes the last outcome used for
selection. The model archive includes the full paired predictions and
forecast.csv. The current forecasts have no realized test score yet.
