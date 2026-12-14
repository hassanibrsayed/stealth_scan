# Task 1 - independent check of the XGBoost results (post hoc, revision round 2)

Standard implementation: xgboost-cpu 3.4.1, XGBClassifier (100 trees, depth 6, learning rate 0.3, balanced sample weights,
random_state = seed), fresh virtual environment ~/xgbcpu in WSL. Second check: HistGradientBoostingClassifier
(sklearn 1.9.0). Same data, splits and seeds. Values: mean over 3 seeds; macro-F1, for external the share of the 205
in-vocabulary windows given the correct class. Source: xgb_check.csv, xgb_check.log.

| experiment | regime | features | xgb_cpu (V4) | standard XGBoost | HistGB | max abs diff |
|---|---|---|---|---|---|---|
| cross | T3+T4 | count19 | 0.528 | 0.528 | 0.623 | 0.095 |
| cross | T3+T4 | norm14 | 0.887 | 0.887 | 0.888 | 0.002 |
| batch C | T3+T4 | count19 | 0.249 | 0.249 | 0.604 | 0.356 |
| batch C | T3+T4 | norm14 | 0.834 | 0.834 | 0.834 | 0.000 |
| batch C | all earlier | count19 | 0.955 | 0.955 | 0.890 | 0.065 |
| batch C | all earlier | norm14 | 0.801 | 0.801 | 0.826 | 0.025 |
| external | T3+T4 | count19 | 0.190 | 0.190 | 0.629 | 0.439 |
| external | T3+T4 | norm14 | 0.654 | 0.654 | 0.678 | 0.024 |
| external | all earlier | count19 | 0.585 | 0.585 | 0.649 | 0.063 |
| external | all earlier | norm14 | 0.820 | 0.820 | 0.820 | 0.000 |
| external | all + C | count19 | 0.644 | 0.644 | 0.629 | 0.015 |
| external | all + C | norm14 | 0.800 | 0.800 | 0.800 | 0.000 |

## Outcome
- **The standard API agrees with V4 exactly** (difference 0; every window gets the same label). The V4 numbers stay.
  Capture detection 0.453 (batch C, T3+T4, count19) and the refused-only rates are also reproduced.
- **HistGradientBoosting is a different algorithm and differs strongly for count-based features** (e.g. 0.604 against
  0.249 on batch C). The weakness is therefore specific to this XGBoost configuration. The sentence "boosted trees are
  not automatically robust" is too general and must be narrowed in V5.
- Identical seeds: with default settings XGBoost uses no row or column sampling, so it is deterministic; in batch C and
  the external check the training set is the same for all seeds. In the cross-condition test the split changes with the
  seed (seed range 0.097 count19, 0.119 norm14).
- Batch C, all earlier, norm14: RF, MLP and MLP-balanced give the same label to every one of the 538 windows, for all
  seeds (DT agrees on 99.3%, CNN-BiLSTM on 95.5-97.4%). Their identical scores and intervals are real.
