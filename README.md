# Freight rate prediction (Spotter ML assessment)

This project predicts the posted rate (in dollars) of a truck load.
It uses the load's lane, distance, equipment, weight, date and market index.

- Model: LightGBM on log(rate per mile). The price is `exp(prediction) x distance`, so it is always positive.
- Split: train on Jan–Aug, test on Sep–Oct. Validation is the 2 months after training, so the test should be the same.
- Final model: trained again on all of Jan–Oct and used for the 12,000 validation loads.

## Run it (3 commands)

Python 3.11 on Windows (macOS/Linux: use `.venv/bin/python`).

```bash
py -3.11 -m venv .venv && .venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train.py
.venv\Scripts\python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

**Data:** Spotter's data files are not in this repo. Before running, put `train_test.csv`, `validation.csv`
and `validation_predictions_template.csv` from the assessment into `data/`.
`data/december_chart_inputs.csv` is included, already filled with the model's December predictions.

`train.py` does everything in one go: it tests the approach, trains the final model, writes
`validation_predictions.csv` and fills `data/december_chart_inputs.csv`, then saves the
numbers in `reports/metrics.json` and `reports/summary.md` and the figures in `reports/figures/`.
`score.py` is Spotter's unchanged scorer. It checks both files and draws
`scorer_results/candidate_december.png`.

Optional:

```bash
.venv\Scripts\python experiments.py     # the checks behind the design choices -> reports/experiments.md
.venv\Scripts\python -m pytest -q       # 15 tests
```

Everything is fixed-seed: the same command gives the same numbers.

## Results

Test set: Sep–Oct 2025 (9,523 loads). The model never saw these prices.
144 test loads (1.5%) have a broken price (see "Key findings"), so we show the error with and without them.

| Model | MAE, clean rows | MAPE, clean rows | RMSE, clean rows | MAE, all rows |
|---|---|---|---|---|
| Baseline 1: one rate per mile x distance | $203.69 | 9.27% | $295.92 | $256.95 |
| Baseline 2: lane median rate per mile x distance | $82.05 | 3.46% | $118.39 | $137.48 |
| **LightGBM (final)** | **$50.44** | **2.13%** | **$72.28** | **$106.34** |
| LightGBM + quote_signal (rejected, see below) | $43.72 | 1.86% | $64.17 | $99.67 |

- Lanes not seen in training: only 22 test loads, MAE $53.76 (seen lanes: $50.43).
  The real validation set has 1,465 loads on unseen lanes, so we also hid lanes and cities on purpose:
  with 15% of lanes hidden the model's MAE is $51.62; with 6 cities hidden it is $57.80 (baseline 2: $78.83 and $82.76).
- By month: September $33.06, October $67.21. October starts a new quarter, and the model cannot know the new
  quarter's price level yet. For the real task that is not a problem, because October is in the final training data.

All numbers come from `reports/summary.md` and `reports/experiments.md`, which the scripts write.

## Key findings from the data

1. **Distance drives the price.** posted_rate and distance have a correlation of 0.909.
   The rate per mile falls with distance: $2.74 under 250 miles, $1.87 over 2,500 miles.
   Equipment matters too: Dry Van $2.05, Flatbed $2.22, Reefer $2.31 per mile.
2. **quote_signal is a trap.** In Jan, Feb, Mar, Jun and Sep it follows the rate per mile almost exactly
   (correlation 0.996–0.997). In Apr, May, Jul and Oct it is a mirror image (about −0.99).
   In August it has no link (−0.02). In Nov and Dec (validation) it also has no link with the typical
   price (−0.004 and −0.016). So we do not use it. Tested on August: with quote_signal the MAE is $83.68, without it $33.03.
3. **Broken prices.** 677 training rows (1.4%) have a rate per mile 2.15x–5.42x or 0.16x–0.47x the typical one.
   98% of normal rows sit between 0.89x and 1.12x, so the gap is clear. We drop them from training only.
4. **Broken weights.** 292 training rows have a negative weight (lowest −47,500) and 300 are missing.
   We treat both as "unknown".
5. **market_index is a daily market number.** Loads on the same day differ by only 0.025; days differ by 0.167.
   So a missing value (374 training rows) is filled with that day's median.
6. **Coordinates add nothing.** Each city has exactly one coordinate pair and the points are shifted,
   so lat/lon are just a second name for the city. We use the city names.
7. **Prices climb at the end of each quarter.** From the first 10 to the last 10 days of March, June and September,
   the price (compared with the typical price for the distance and equipment) rose +4.01%, +2.79% and +2.40%.
8. **New lanes and cities.** Validation has 72 cities, training has 64. 1,447 validation loads touch one of
   the 8 new cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego).

## Design choices

- **Target = log(rate per mile).** One lane can be 100 or 3,000 miles. Per mile, prices are on one scale,
  and the log turns "10% more expensive" into a simple shift.
- **Features (9):** log distance, equipment, weight, market_index, quarter, days to quarter end,
  lane premium, pickup-city premium, delivery-city premium.
- **Premiums = target encoding without leakage.** A premium is how much more a lane (or city) pays per mile
  than a typical load with the same distance and equipment. Training rows get it out-of-fold (5 folds),
  so a row never sees its own price. Unseen lanes or cities get 0 (= typical).
- **Date features only mix with equipment.** A LightGBM interaction constraint makes the quarter-end rise one
  shared pattern. So the model applies it to December too, where there is no data. A free model learned
  only +1.03% for December against +2.39% to +2.82% for the other quarters. The constrained one learned +2.60% to +2.70% for all four.
- **No straight-line trend.** It helped on 2 backtests but more than doubled the error on the third ($84.28 vs $34.90).
- **December chart:** the inputs have no market_index. It is a daily market number, and validation.csv has it for
  every December day, so we use that day's median (no prices used). The line goes from $824.11 (1 Dec) to
  $869.97 (31 Dec): a weekly market wave plus the quarter-end rise.

## Files

| Path | What it is |
|---|---|
| `train.py` | One command for the whole pipeline |
| `freight/data.py` | Loading and cleaning (weights, market_index, outlier rule) |
| `freight/features.py` | Features and the leak-free lane/city premiums |
| `freight/models.py` | The 2 baselines and the LightGBM model |
| `freight/pipeline.py` | The steps: time split, cold-start check, quote_signal check, final fit, outputs |
| `freight/plots.py` | Report figures |
| `experiments.py` | Backtests behind the design choices |
| `tests/` | Cleaning, leakage, model and output-format tests |
| `REPORT.md` / `REPORT.pdf` | The report for Spotter. Rebuild the PDF with `node tools/build_report_pdf.mjs` (needs Node, Microsoft Edge and `playwright-core`) |
| `HOW-IT-WORKS.md` | Plain-English explainer of every part |
| `score.py` | Spotter's scorer, unchanged |
| `data/december_chart_inputs.csv` | Spotter's December inputs, filled with predictions by `train.py`. The other data files are not included (see "Data" above) |

## Limits

- All three backtests show the model predicts about 0.5–1.5% too low, because prices drift up over the year and
  trees do not continue a trend. A safe trend fix needs more months of data.
- About 1.5% of prices are broken in a way no feature explains. If validation has them too, they will add to the error.
- 12% of validation loads touch a city never seen in training. For them the model falls back to distance,
  equipment and the market (hidden-city test: MAE $57.80 vs $50.44 overall).
