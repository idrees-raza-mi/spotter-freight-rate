# Experiments (written by experiments.py, do not edit by hand)

Clean test rows only (flagged outliers left out). Bias > 0 means predictions are too low.

## A. Date features

| Split | Variant | Rows | MAE ($) | MAPE | RMSE ($) | Bias |
|---|---|---|---|---|---|---|
| Train Jan-Aug, test Sep-Oct (main split) | Free (no constraint) | 9379 | 43.75 | 1.85% | 63.10 | +1.36% |
| Train Jan-Aug, test Sep-Oct (main split) | Date x equipment only (final) | 9379 | 50.44 | 2.13% | 72.28 | +1.46% |
| Train Jan-Aug, test Sep-Oct (main split) | Date x equipment only + straight-line trend | 9379 | 34.76 | 1.50% | 50.18 | -0.53% |
| Train Jan-Apr, test May-Jun (like the real task) | Free (no constraint) | 9571 | 49.43 | 2.04% | 71.34 | +1.50% |
| Train Jan-Apr, test May-Jun (like the real task) | Date x equipment only (final) | 9571 | 41.05 | 1.70% | 59.30 | +1.07% |
| Train Jan-Apr, test May-Jun (like the real task) | Date x equipment only + straight-line trend | 9571 | 37.35 | 1.55% | 54.12 | -0.43% |
| Train Jan-Jul, test Aug-Sep (like the real task) | Free (no constraint) | 9297 | 34.24 | 1.48% | 49.61 | +0.60% |
| Train Jan-Jul, test Aug-Sep (like the real task) | Date x equipment only (final) | 9297 | 34.90 | 1.49% | 51.01 | +0.54% |
| Train Jan-Jul, test Aug-Sep (like the real task) | Date x equipment only + straight-line trend | 9297 | 84.28 | 3.62% | 108.93 | -3.41% |

Average MAE over the 3 splits:

- Free (no constraint): $42.47
- Date x equipment only (final): $42.13
- Date x equipment only + straight-line trend: $52.13

## B. Quarter-end rise learned by the model (trained on all Jan-Oct)

December chart load, market_index held at 0.95. Price on day 1 and day 28 of the last month of each quarter (Mar, Jun, Sep, Dec).

| Variant | Quarter | Day 1 ($) | Day 28 ($) | Rise |
|---|---|---|---|---|
| Free (no constraint) | Q1 | 796.20 | 818.68 | +2.82% |
| Free (no constraint) | Q2 | 816.95 | 836.76 | +2.43% |
| Free (no constraint) | Q3 | 819.68 | 839.28 | +2.39% |
| Free (no constraint) | Q4 | 835.39 | 844.02 | +1.03% |
| Date x equipment only (final) | Q1 | 791.18 | 811.77 | +2.60% |
| Date x equipment only (final) | Q2 | 809.82 | 831.66 | +2.70% |
| Date x equipment only (final) | Q3 | 816.92 | 838.95 | +2.70% |
| Date x equipment only (final) | Q4 | 835.70 | 857.45 | +2.60% |

## C. quote_signal on August (the month where it has no link to price, like Nov-Dec)

| Split | Variant | Rows | MAE ($) | MAPE | RMSE ($) | Bias |
|---|---|---|---|---|---|---|
| Train Jan-Jul, test Aug | Final model (no quote_signal) | 4691 | 33.03 | 1.43% | 48.04 | +0.40% |
| Train Jan-Jul, test Aug | Final model + quote_signal | 4691 | 83.68 | 4.17% | 114.88 | +1.74% |
