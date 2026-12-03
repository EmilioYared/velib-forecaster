# Experiments and the production model

Tracking server and Model Registry: [DagsHub MLflow](https://dagshub.com/EmilioYared/velib-forecaster.mlflow), experiment `velib-forecaster`, registered model `velib-forecaster`.

## Primary metric

**MAE in bikes on the hold-out of the selected dataset version. Lower is better.**

It is the number a user feels: "the app said 8 bikes, there were 6" is an error of 2. It is in the same unit as the answer the app shows, it does not let a few very large stations dominate the way a squared error does, and it compares directly with the simplest possible forecast.

That simplest forecast is the **naive "no change" forecast**: the station will have in 60 minutes what it has now. Bike counts move slowly, so this is hard to beat, and a model that cannot beat it has no reason to be in production. Every run logs `naive_mae` on the same rows.

Secondary metrics, logged but not used for decisions: `rmse`, `gain_over_naive`, and `within_2_bikes` (share of predictions within two bikes of the truth).

## Quality gates

Defined in `ml/policy.py` before any evaluation, and changed only through a pull request.

| Gate | Rule | Why |
|---|---|---|
| Quality floor | Candidate MAE at most 95% of the naive MAE on the same rows | A floor tied to a meaningful reference rather than an arbitrary number |
| Minimum improvement | Candidate MAE at least 0.05 bikes below the champion's on the same rows | Smaller differences are noise, and a model change is a risk |
| First release | No champion yet, so only the floor applies | |
| Retraining rule | Retrain for a dataset version the champion has not seen, or when the champion's MAE has grown by 0.10 bikes or more | New data or a real drop, not a schedule |

The floor is checked first: beating a bad champion is not enough.

## Why 60 minutes, and why no recent-history features

Measured on held-out days before any product code was written:

| Horizon | Naive MAE | Model MAE | Gain |
|---|---|---|---|
| 30 min | 1.37 | 1.36 | about 1% |
| 60 min | 2.03 | 1.87 | 8% |
| 120 min | 3.10 | 2.50 | 19% |

At 30 minutes no model beats "no change", so the product predicts at 60 minutes.

Adding the bike count 15, 30 and 60 minutes ago changed the 60-minute MAE from 1.866 to 1.864. That is nothing, and it would have made every prediction depend on stored history. The model uses the current state, the time, and the station's usual pattern at that hour.

## Runs

| Run | Dataset | Configuration | MAE | Naive | Gain | MLflow run | Commit |
|---|---|---|---|---|---|---|---|
| `baseline-v1` (manual, phase 3) | v1 | Gradient boosting, squared error, plain station profile | 1.865 | 2.032 | 8.2% | [`edf5d594`](https://dagshub.com/EmilioYared/velib-forecaster.mlflow/#/experiments/0/runs/edf5d594c7cb499f8d376d39e3b6da54) | `edf0b48` |

Each run logs the Git commit, dataset version, DVC hash, hyperparameters, metrics, the model, and evaluation artifacts: residual histogram, error by hour of day against the naive forecast, per-station errors, and `metrics.json`.

## Continuous training runs

| # | Date | Model name | Dataset | Outcome | Reason | Champion before → after | GitHub run | MLflow run |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-02 | `velib-forecaster-staging` | v1 | promoted | First release (rehearsal): MAE 1.865 meets the floor 1.930 | none → 1 | [46873809786](https://github.com/EmilioYared/velib-forecaster/actions/runs/46873809786) | `07ae60be` |
| 2 | 2026-12-02 | `velib-forecaster` | v1 | promoted | **Initial release**: MAE 1.865 meets the floor 1.930 | none → 1 | [46874507080](https://github.com/EmilioYared/velib-forecaster/actions/runs/46874507080) | [`7230f818`](https://dagshub.com/EmilioYared/velib-forecaster.mlflow/#/experiments/0/runs/7230f818efdb43babef8b56d4c36348c) |
| 3 | 2026-12-03 | `velib-forecaster-staging` | v2 | rejected | Baseline settings retrained on v2 (rehearsal): MAE 1.933 is above the floor 1.915 | 1 → 1 | [47058222966](https://github.com/EmilioYared/velib-forecaster/actions/runs/47058222966) | `5663dbae` |
| 4 | 2026-12-03 | `velib-forecaster` | v2 | rejected | **Candidate fails its gate, champion retained**: MAE 1.933 is above the floor 1.915. Champion on the same rows: 1.998 | 1 → 1 | [47058838325](https://github.com/EmilioYared/velib-forecaster/actions/runs/47058838325) | `9843e949` |
| 5 | 2026-12-03 | `velib-forecaster-staging` | v2 | promoted | Tuned settings (rehearsal): MAE 1.871 beats champion 1.998 by 0.127 | 1 → 2 | [47059924071](https://github.com/EmilioYared/velib-forecaster/actions/runs/47059924071) | `f44d1de5` |
| 6 | 2026-12-03 | `velib-forecaster` | v2 | promoted | **v2 run that retrains and promotes**: MAE 1.871 beats champion 1.998 by 0.127, floor 1.915 met. Live app reloaded and verified on version 2 | 1 → 2 | [47060592433](https://github.com/EmilioYared/velib-forecaster/actions/runs/47060592433) | [`4750461d`](https://dagshub.com/EmilioYared/velib-forecaster.mlflow/#/experiments/0/runs/4750461daa4a4eb093508abb42cbc6ee) |
| 7 | 2026-12-03 | `velib-forecaster` | v2 | retained | **Champion retained**: already trained on v2 and not degraded (1.871 on the hold-out), so no retraining | 2 → 2 | [47061700705](https://github.com/EmilioYared/velib-forecaster/actions/runs/47061700705) | `15c82570` |

Runs 3 and 4 used the baseline configuration. Retraining it on v2 improves on the champion (1.933 against 1.998) but not enough to pass the quality floor, so nothing was registered. The tuned configuration (#22) is the response to that, and runs 5 and 6 are the same workflow after that change.

## Rollback runs

| # | Date | Model name | Requested version | Result | Champion before → after | GitHub run | MLflow run |
|---|---|---|---|---|---|---|---|
| R1 | 2026-12-02 | `velib-forecaster` | 99 | **Refused**: no such version. Alias not moved, live app untouched | 1 → 1 | [46894173915](https://github.com/EmilioYared/velib-forecaster/actions/runs/46894173915) | none |
| R2 | 2026-12-03 | `velib-forecaster` | 1 | **Rolled back**. Live app reloaded from version 2 to version 1, verified with a live prediction | 2 → 1 | [47061994671](https://github.com/EmilioYared/velib-forecaster/actions/runs/47061994671) | `a89a4eb6` |
| R3 | 2026-12-03 | `velib-forecaster` | 2 | Rolled forward again with the same workflow, verified live | 1 → 2 | [47062180323](https://github.com/EmilioYared/velib-forecaster/actions/runs/47062180323) | `4aba701a` |

## The required demonstrations

| Requirement | Evidence |
|---|---|
| Initial release | Run 2: baseline trained on v1 becomes version 1 |
| A v2 run that actually retrains | Runs 4 and 6: both train a candidate because the champion had not seen v2 |
| A promotion | Run 6: version 2 replaces version 1, and the live site reports version 2 |
| A candidate that fails its gates, champion retained, reason logged | Run 4: rejected by the quality floor |
| A run in which the champion is retained | Run 7 |
| A rollback, verified with a live prediction | R2, and the refused request R1 |
| Controlled promotions and rejections under a separate model name | Runs 1, 3 and 5 on `velib-forecaster-staging` |

## What was tried and what it showed

All figures are MAE in bikes, measured offline during design. The runs that matter are repeated through the pipeline and logged.

| Model | Trained on | v1 hold-out | v2 hold-out |
|---|---|---|---|
| Naive "no change" | | 2.032 | 2.016 |
| Ridge regression | v1 | 1.992 (1.9%) | |
| Baseline: gradient boosting, squared error, plain profile | v1 | 1.865 (8.2%) | 1.998 (0.9%) |
| Same baseline configuration | v2 | | 1.933 (4.1%) |
| Tuned: absolute error, leak-free profile with shrinkage | v1 | 1.827 (10.1%) | 1.904 (5.5%) |
| Same tuned configuration | v2 | | 1.871 (7.2%) |

What this says:

- **Ridge fails the floor** (1.9% against the required 5%), so the baseline is gradient boosting.
- **The baseline does not survive the holidays.** Trained on term weeks, it is 8.2% better than naive in term time and 0.9% better in the first holiday week. That drop is the reason to retrain on v2.
- **Retraining the baseline configuration is not enough.** On v2 it reaches 4.1%, below the floor. The gate rejects it.
- **Two changes fix most of it.** The station profile was computed from the same rows the model trained on, so each row's profile contained its own answer and the model learned to trust it too much. Computing it without the row's own day, and shrinking rarely seen station/hour profiles towards zero, removes that leak. Training on absolute error optimises the metric we report.

## On live data

The hold-out numbers above come from October. Since 3 December the app also scores the serving model on current data: every ten minutes it predicts all stations from the collector's snapshot of an hour ago and compares with the newest snapshot (`GET /accuracy`, and the dashboard).

First day, version 2, one check per hour on 3 December 2026 (UTC):

| Truth at | Model | No change | Gain |
|---|---|---|---|
| 07:02 | 2.175 | 2.656 | +18.1% |
| 08:02 | 3.023 | 4.329 | +30.2% |
| 09:03 | 2.773 | 3.382 | +18.0% |
| 11:03 | 1.488 | 1.464 | -1.6% |
| 14:03 | 1.539 | 1.510 | -1.9% |
| 16:03 | 2.114 | 1.993 | -6.1% |
| 17:03 | 2.363 | 2.708 | +12.7% |
| **17 hourly checks** | **1.524** | **1.678** | **+9.1%** |

This is data from six weeks after the training period. The model earns its place in the rush hours and is level with no change when bike counts barely move.

**Shadow mode on production.** Version 1 was set as the challenger of version 2 on 3 December. Both score the same snapshots. First reading, truth at 19:03 UTC over 1,497 stations: champion (version 2) 2.506, challenger (version 1) 2.676, no change 2.785. On live data the promoted version is ahead of the one it replaced, by 0.17 bikes, in line with the 0.127 measured on the hold-out when it was promoted.

## Known limits

- **Outside the rush hours.** In the middle of the day and at night the model is within a few percent of the naive forecast, sometimes slightly worse (see the live table above).
- **Weekends.** On weekend days the tuned model is about as good as the naive forecast, not better (MAE 1.509 against 1.503 on 24 and 25 October). The training data contains only one or two weekends. Both hold-outs are weekdays, so the reported gains describe weekdays.
- **Short history.** Three weeks of data. Seasonal effects, weather and events are not modelled.
- **Model files depend on the serving code.** The saved model refers to `ml/model.py`, which ships in the image. A change to that file must stay compatible with the registered versions that can still be rolled back to.

## Production model

| | |
|---|---|
| Registered model | `velib-forecaster` |
| Version holding `champion` | **2** |
| Trained on | Dataset v2 (DVC `1a7f2940ffff5f5d74ee9b5160a99400.dir`), tuned configuration, commit `3bd2b79` |
| Hold-out MAE | 1.871 bikes on 22 and 23 October, against 2.016 for the naive forecast (7.2% better) |
| Decision | Promoted in run 6: the floor (1.915) is met and it beats version 1 by 0.127 bikes on the same rows, more than the 0.05 required |
| Previous approved version | 1 (baseline on v1). It scores 1.998 on the v2 hold-out. Restorable with the rollback workflow, as shown in R2 |
| Serving | https://velib-forecaster.onrender.com/model-info reports the version loaded |

**Why version 2 is the production choice.** It is the only configuration that passes both gates on the most recent data. Version 1 was a sound first release in term time but loses almost all its advantage in the holiday week. Retraining the same configuration was not enough and the gate said so. Version 2 was promoted by the rule, not by hand.

This section is updated whenever `champion` moves.
