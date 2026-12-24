# Results (written by train.py, do not edit by hand)

## Data facts (raw files, before cleaning unless noted)
- Training: 48,000 rows, 2025-01-01 to 2025-10-31. Validation: 12,000 rows, 2025-11-01 to 2025-12-31.
- Correlation of posted_rate with distance: 0.909.
- Weight below zero: 292 training rows, 145 validation rows (lowest -47,500). Weight missing: 300 training, 165 validation.
- market_index missing: 374 training, 249 validation. Spread inside one day: 0.025; spread between days: 0.167. Every December day has at least 163 validation loads.
- posted_rate from $57.22 to $25,533.00. Outlier rule drops 677 training rows: 340 too high (2.15x to 5.42x the typical rate per mile), 337 too low (0.16x to 0.47x). Normal rows: 98% sit between 0.89x and 1.12x.
- Coordinates: at most 1 coordinate pair per city, so lat/lon add nothing beyond the city name.
- Cities: 64 in training, 72 in validation. New in validation: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego.
- Median rate per mile by equipment (clean rows): Dry Van $2.05, Flatbed $2.22, Reefer $2.31.
- Median rate per mile by distance (clean rows): under 250 mi $2.74, 250-2,500 mi $2.14, over 2,500 mi $1.87.
- Price rise from the first 10 days to the last 10 days of the last month of a quarter (vs the typical price for distance and equipment): March +4.01%, June +2.79%, September +2.40%.

Time split: fit on 38,477 Jan-Aug rows (533 dropped as outliers), test on 9,523 Sep-Oct rows (144 flagged as outliers, 22 on lanes not seen in Jan-Aug).

## Sep-Oct test, clean rows (flagged outliers left out)
| Model | Rows | MAE ($) | MAPE | RMSE ($) |
|---|---|---|---|---|
| Baseline 1: one rate per mile x distance | 9379 | 203.69 | 9.27% | 295.92 |
| Baseline 2: lane rate per mile x distance | 9379 | 82.05 | 3.46% | 118.39 |
| LightGBM model (final) | 9379 | 50.44 | 2.13% | 72.28 |
| LightGBM + quote_signal (rejected) | 9379 | 43.72 | 1.86% | 64.17 |

## Sep-Oct test, all rows (outliers included)
| Model | Rows | MAE ($) | MAPE | RMSE ($) |
|---|---|---|---|---|
| Baseline 1: one rate per mile x distance | 9523 | 256.95 | 11.63% | 684.25 |
| Baseline 2: lane rate per mile x distance | 9523 | 137.48 | 5.95% | 638.79 |
| LightGBM model (final) | 9523 | 106.34 | 4.62% | 633.62 |
| LightGBM + quote_signal (rejected) | 9523 | 99.67 | 4.35% | 632.26 |

## Seen vs unseen lanes (clean rows)
| Model | Lanes | Rows | MAE ($) | MAPE | RMSE ($) |
|---|---|---|---|---|---|
| Baseline 1: one rate per mile x distance | seen lane | 9357 | 203.61 | 9.27% | 295.76 |
| Baseline 1: one rate per mile x distance | unseen lane | 22 | 235.09 | 9.15% | 360.32 |
| Baseline 2: lane rate per mile x distance | seen lane | 9357 | 82.07 | 3.46% | 118.43 |
| Baseline 2: lane rate per mile x distance | unseen lane | 22 | 73.48 | 3.22% | 99.74 |
| LightGBM model (final) | seen lane | 9357 | 50.43 | 2.13% | 72.27 |
| LightGBM model (final) | unseen lane | 22 | 53.76 | 2.23% | 78.49 |
| LightGBM + quote_signal (rejected) | seen lane | 9357 | 43.71 | 1.86% | 64.17 |
| LightGBM + quote_signal (rejected) | unseen lane | 22 | 45.74 | 1.90% | 63.34 |

## By month (clean rows)
| Model | Month | Rows | MAE ($) | MAPE | RMSE ($) |
|---|---|---|---|---|---|
| Baseline 1: one rate per mile x distance | Sep | 4606 | 212.33 | 9.53% | 308.40 |
| Baseline 2: lane rate per mile x distance | Sep | 4606 | 83.51 | 3.50% | 121.40 |
| LightGBM model (final) | Sep | 4606 | 33.06 | 1.41% | 48.09 |
| LightGBM + quote_signal (rejected) | Sep | 4606 | 27.77 | 1.18% | 41.46 |
| Baseline 1: one rate per mile x distance | Oct | 4773 | 195.34 | 9.01% | 283.37 |
| Baseline 2: lane rate per mile x distance | Oct | 4773 | 80.63 | 3.41% | 115.42 |
| LightGBM model (final) | Oct | 4773 | 67.21 | 2.82% | 89.64 |
| LightGBM + quote_signal (rejected) | Oct | 4773 | 59.10 | 2.52% | 80.20 |

## Cold start: lanes or cities hidden from training on purpose (hidden cities: Kansas City, Madison, Providence, San Francisco, St. Louis, Washington)
| Case | Model | Rows | MAE ($) | MAPE | RMSE ($) |
|---|---|---|---|---|---|
| 15% of lanes hidden | Baseline 2: lane rate per mile x distance | 1291 | 78.83 | 3.60% | 107.47 |
| 15% of lanes hidden | LightGBM model (final) | 1291 | 51.62 | 2.22% | 72.82 |
| 6 cities hidden | Baseline 2: lane rate per mile x distance | 1116 | 82.76 | 3.37% | 116.65 |
| 6 cities hidden | LightGBM model (final) | 1116 | 57.80 | 2.27% | 85.46 |

## quote_signal by month (correlation)
| Month | Set | With real rate per mile | With typical rate per mile |
|---|---|---|---|
| 1 | train | 0.996 | 0.933 |
| 2 | train | 0.996 | 0.93 |
| 3 | train | 0.997 | 0.926 |
| 4 | train | -0.993 | -0.923 |
| 5 | train | -0.994 | -0.928 |
| 6 | train | 0.997 | 0.933 |
| 7 | train | -0.994 | -0.922 |
| 8 | train | -0.02 | -0.021 |
| 9 | train | 0.997 | 0.934 |
| 10 | train | -0.994 | -0.927 |
| 11 | validation | - | -0.004 |
| 12 | validation | - | -0.016 |

## Final model
- Trained on 47,323 rows (677 of 48,000 dropped as outliers).
- Validation: 12,000 predictions, from $194.82 to $7,091.54. 1,465 rows are on lanes not in training, 1,447 rows touch a city not in training.
- Feature importance (share of gain): log_distance 63.3%, equipment 20.1%, weight 4.3%, lane_premium 3.5%, market_index 3.3%, quarter 2.0%, days_to_quarter_end 1.4%, pickup_premium 1.1%, delivery_premium 1.0%

## December chart
- First day 2025-12-01: $824.11. Last day 2025-12-31: $869.97.
- Lowest $824.11 (2025-12-01), highest $869.97 (2025-12-31).
- Same model, market_index held at 0.9211: $833.16 on Dec 1, $858.26 on Dec 31 (average day-to-day move $1.06).
- Separate model trained without market_index: from $830.81 to $866.27 (average day-to-day move $4.39).
- Submitted line: average day-to-day move $6.46.

Run time: 11.5 s.
