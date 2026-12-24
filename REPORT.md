# Freight Rate Prediction: Report

Spotter Machine Learning Engineer assessment. All numbers below come from `python train.py`
(`reports/summary.md`) and `python experiments.py` (`reports/experiments.md`). Fixed seeds, so they repeat exactly.

## 1. How I split and validated the data

**The real task is a forecast.** Training data covers 1 Jan to 31 Oct 2025. The 12,000 validation loads are
from 1 Nov to 31 Dec 2025, the two months after. So a random split would be too easy: it would let the
model learn from days that sit between test days. I used a **time split** that copies the real task:

| Step | Data | Rows | Purpose |
|---|---|---|---|
| Fit | Jan–Aug 2025 | 38,477 (533 broken prices dropped) | Train baselines and model |
| Test | Sep–Oct 2025 | 9,523 (144 flagged as broken) | Measure error on unseen future months |
| Final fit | Jan–Oct 2025 | 48,000 (677 broken prices dropped) | The model that predicts validation |

**Rules that keep the test honest**

- Every cleaning rule and every learned number (typical prices, lane premiums) is fitted on the fit rows only.
- Lane and city premiums for training rows are computed **out-of-fold** (5 folds), so a row never sees its own price.
  A unit test checks this.
- Broken prices are dropped from training only. On the test set I report the error **with and without** them,
  because no model can predict them and they would hide the real differences.
- Spotter has not named its metric, so I report MAE, MAPE and RMSE.

**Results on the Sep–Oct test**

| Model | MAE (clean) | MAPE (clean) | RMSE (clean) | MAE (all rows) |
|---|---|---|---|---|
| Baseline 1: one rate per mile x distance | $203.69 | 9.27% | $295.92 | $256.95 |
| Baseline 2: lane median rate per mile x distance | $82.05 | 3.46% | $118.39 | $137.48 |
| **LightGBM (final)** | **$50.44** | **2.13%** | **$72.28** | **$106.34** |
| LightGBM + quote_signal (rejected) | $43.72 | 1.86% | $64.17 | $99.67 |

Clean = 9,379 loads, all rows = 9,523 loads. The model's MAE is 39% lower than the best baseline's.

**Seen vs unseen lanes.** In the test only 22 loads are on lanes not seen in Jan–Aug (MAE $53.76; seen lanes $50.43).
But 1,465 validation loads are on unseen lanes, and 1,447 touch one of 8 cities that are not in training at all.
So I hid lanes and cities from training on purpose and measured again:

| Hidden from training | Test loads | Baseline 2 MAE | Model MAE |
|---|---|---|---|
| 15% of lanes (cities still known) | 1,291 | $78.83 | $51.62 |
| 6 whole cities | 1,116 | $82.76 | $57.80 |

**Two more backtests in the same position as the real task.** The real task trains up to the end of the
first month of a quarter (October) and predicts months 2 and 3 (November, December). I repeated that twice:

| Backtest | Final model MAE | Free model MAE | Final model bias |
|---|---|---|---|
| Train Jan–Aug, test Sep–Oct (main split) | $50.44 | $43.75 | +1.46% |
| Train Jan–Apr, test May–Jun | $41.05 | $49.43 | +1.07% |
| Train Jan–Jul, test Aug–Sep | $34.90 | $34.24 | +0.54% |
| Average | $42.13 | $42.47 | |

"Free model" = the same model without the date constraint in section 4. It wins the main split. In that split
the test month October starts a new quarter that no model has seen yet (final model: $67.21 MAE in October,
$33.06 in September). The real task does not have this problem: October is in the final training data, so the
price level of the quarter is known. On the two backtests that copy the real task, the final model wins one and
ties the other. Bias > 0 means the predictions are too low (see Limits).

![Weekly bias on the test set](reports/figures/weekly_bias_test.png)

## 2. December chart (from score.py)

![Candidate December chart from score.py](scorer_results/candidate_december.png)

The fixed load (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) goes from **$824.11 on 1 December
to $869.97 on 31 December**. Two things move it:

1. **A weekly market wave.** The chart inputs have no market_index. But it is a market-wide daily number
   (loads on the same day differ by 0.025, days differ by 0.167), and validation.csv has at least 163 loads
   for every December day. So I use that day's median market_index. No prices are used.
2. **The quarter-end rise.** Prices climbed in the last weeks of March, June and September. With market_index
   held fixed, the model's December line rises from $833.16 to $858.26 and moves only $1.06 a day on average.

What the model cannot know: training has no December. Trees do not continue trends, so the model only reuses
patterns it has seen (the quarter-end rise and the market wave). A December holiday effect, if it exists,
is not in the data and is not in the chart. I also trained a model without market_index. Its December line
jumps around more ($4.39 a day on average) because it copies the market wave from other quarters onto the wrong days.

![The December load priced for every day of 2025](reports/figures/december_context.png)

## 3. Key findings and data-quality issues

| Finding | Numbers | What I did |
|---|---|---|
| Distance drives price | Correlation 0.909. $2.74/mile under 250 mi, $1.87 over 2,500 mi | Target = log(rate per mile); log distance is a feature |
| quote_signal changes meaning | Follows price in 5 months (0.996–0.997), mirror image in 4 (about −0.99), no link in Aug (−0.02), Nov (−0.004), Dec (−0.016) | Not used. On August: MAE $83.68 with it, $33.03 without |
| Broken prices | 677 training rows: 340 at 2.15x–5.42x, 337 at 0.16x–0.47x the typical rate per mile. 98% of normal rows: 0.89x–1.12x | Dropped from training only |
| Broken weights | 292 negative (lowest −47,500), 300 missing in training | Set to unknown (LightGBM handles it) |
| Missing market_index | 374 training, 249 validation | Same day's median |
| Shifted coordinates | 1 coordinate pair per city | Not used; city names carry the same information |
| New cities | 8 cities (1,447 validation loads) not in training | Premium = 0 (typical); model falls back to distance, equipment, market |

![quote_signal by month](reports/figures/quote_signal_by_month.png)

## 4. The model and why

- **LightGBM**, predicting log(rate per mile). The price is exp(prediction) x distance, so it is always positive.
  Trees handle the bend in price vs distance, missing weights and equipment differences without hand-made rules.
- **9 features:** log distance, equipment, weight, market_index, quarter, days to quarter end, and three premiums
  (lane, pickup city, delivery city). Feature importance (share of gain): log distance 63.3%, equipment 20.1%,
  weight 4.3%, lane premium 3.5%, market_index 3.3%, quarter 2.0%, days to quarter end 1.4%, pickup 1.1%, delivery 1.0%.
- **Date features may only combine with equipment** (a LightGBM interaction constraint). Then the quarter-end
  rise is one shared pattern. Trained on all of Jan–Oct, the final model learned a +2.60% to +2.70% rise for each quarter,
  December included. The free model learned +2.39% to +2.82% for Q1–Q3 but only +1.03% for December.
- **Tried and rejected:** quote_signal (see above), and a straight-line time trend. The trend helped on two
  backtests but more than doubled the error on the third ($84.28 vs $34.90).

## 5. Limits

- In all three backtests the predictions are 0.54% to 1.46% too low on average. Prices drift up over the year,
  and trees do not continue that drift. More months of data would allow a safe trend fix.
- About 1.5% of prices are broken in a way no feature explains. They will add to any error on validation.
- For the 8 new cities the model falls back to the typical premium (hidden-city test: MAE $57.80).
