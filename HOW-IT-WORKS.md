# How it works (plain English)

This file explains every part of the project in simple words, so you can explain it in an interview.
All numbers come from `reports/summary.md` and `reports/experiments.md`.

---

## 1. The problem in one sentence

A truck load goes from city A to city B. We must guess its price (`posted_rate`, in dollars)
for 12,000 loads in November and December 2025. We have 48,000 loads with known prices from January to October 2025.

## 2. The columns

| Column | Meaning | Do we use it? |
|---|---|---|
| `pickup`, `delivery` | Start and end city | Yes, through the "premiums" (section 5) |
| `pickup_lat/lon`, `delivery_lat/lon` | Coordinates | No. Each city has exactly 1 coordinate pair and the points are shifted. They are just a second city name. |
| `distance` | Miles | Yes, the most important input |
| `equipment` | Dry Van, Reefer (fridge truck), Flatbed | Yes |
| `weight` | Pounds | Yes. Negative or missing = unknown |
| `date` | Day of the load | Yes, as `quarter` and `days_to_quarter_end` |
| `market_index` | A daily number for how hot the market is | Yes. Missing = that day's median |
| `quote_signal` | Looks like a price quote | No. It changes meaning by month (section 4) |
| `posted_rate` | The price. This is what we predict. | Target |

## 3. What happens when you run `python train.py`

1. **Load and clean** (`freight/data.py`).
   - Weight below zero or missing becomes "unknown". LightGBM can work with unknown values.
   - Missing market_index becomes the median of the other loads that day.
   - No validation row is ever removed.
2. **Test the idea** (`time_split_evaluation` in `freight/pipeline.py`).
   Train on January to August. Test on September and October. Compare 2 simple baselines with the model.
3. **Cold-start test** (`cold_start_checks`). Hide 15% of lanes, then 6 whole cities, from training,
   and measure the error on them. This copies the 1,465 validation loads on lanes we never saw.
4. **quote_signal check** (`quote_signal_check`). Month by month: does quote_signal move with the price?
5. **Final model** (`fit_final_models`). Train again on all of January to October.
6. **Write the outputs.** `validation_predictions.csv` (12,000 rows) and the December file.
7. **Save numbers and charts** to `reports/`.

Then `python score.py ...` (Spotter's file) checks both outputs and draws the December chart.

## 4. The traps in the data and what I did

**quote_signal.** In January, February, March, June and September it is almost the same as the rate per mile
(correlation 0.996 to 0.997). In April, May, July and October it is a mirror image (about −0.99).
In August it has no link at all (−0.02). For November and December we have no prices, but we can compare
quote_signal with the "typical" price for the distance and equipment: the link is −0.004 and −0.016, so no link,
like August. A model that learned "quote_signal = price" would be wrong in those months.
Proof: trained up to July and tested on August, the model with quote_signal has MAE $83.68, without it $33.03.

**Broken prices.** Some prices are 2.15 to 5.42 times, or 0.16 to 0.47 times, the typical rate per mile for that
distance and equipment. 98% of normal loads are between 0.89 and 1.12 times. So the gap is huge, and a cut at
1.5 times is safe. The rule removes 677 of 48,000 training rows (340 too high, 337 too low).
We remove them **only from training**. We never remove validation rows, and on the test set we show the error with and without them.

**Negative weights.** 292 training rows (lowest −47,500) and 300 missing. We make them "unknown".
I did not flip the sign, because I cannot be sure the rest of the row is right.

**Missing market_index.** 374 training rows. Inside one day, loads differ by only 0.025; between days by 0.167.
So "that day's median" is a very good guess.

**New cities.** Validation has 8 cities that training never had (Allentown, Charlotte, Chicago, Jackson,
Knoxville, Laredo, Norfolk, San Diego). 1,447 validation loads touch one of them.

## 5. The model, piece by piece

**Target: log(rate per mile).**
A 100-mile load and a 3,000-mile load have very different prices, but similar prices per mile.
Taking the log means "10% more expensive" is the same step for a cheap or an expensive load.
At the end: price = exp(prediction) × distance. exp() is always positive, so the price is always positive.

**Typical price ("base curve", `BaseCurve` in `freight/features.py`).**
A straight-line fit: log(rate per mile) from log(distance) and equipment. Only 4 numbers.
It tells us the normal price for a load of this distance and equipment.

**Premiums (target encoding, `TargetEncoder`).**
For each lane (for example "Lexington -> Fort Wayne"), the premium is the average of
log(real price) − log(typical price) over its training loads. Positive = this lane pays more than normal.
Same for each pickup city and each delivery city.
- **Smoothing:** premium = sum / (count + 5). A lane with 2 loads gets pulled towards 0, because 2 loads can be luck.
- **No leakage, out-of-fold:** for training rows, we split them into 5 groups. A row's premium is computed from the
  other 4 groups only. So the model never sees a row's own price inside its features. A test
  (`tests/test_encoding.py`) changes one row's price and checks that its own premium does not move.
- **Unseen lane or city:** premium = 0, which means "typical". The model then uses distance, equipment and market.

**Date features.**
- `quarter` (1 to 4): the price level of each quarter.
- `days_to_quarter_end`: prices climb in the last weeks of each quarter. From the first 10 to the last 10 days
  of March, June and September, the price (vs typical) rose +4.01%, +2.79% and +2.40%.

**LightGBM.** Many small decision trees. Each new tree fixes the mistakes of the trees before it.
600 trees, learning rate 0.03, fixed seed. It handles curves, missing values and categories by itself.

**The interaction constraint (the one "clever" setting).**
Normally a tree can mix any features. I tell LightGBM: a date feature may only be mixed with equipment.
Why: then the quarter-end rise is one shared pattern for all lanes. December has no data, so the model must reuse the
pattern from March, June and September. With the constraint it learned a rise of +2.60% to +2.70% for every
quarter, December included. Without it, December got only +1.03%, while the other quarters got +2.39% to +2.82%.

**Feature importance (share of gain):** log distance 63.3%, equipment 20.1%, weight 4.3%, lane premium 3.5%,
market_index 3.3%, quarter 2.0%, days to quarter end 1.4%, pickup 1.1%, delivery 1.0%.

## 6. How I tested it (the split)

- The real task predicts the 2 months **after** training. So the test must also be **later** than training.
  A random split would be too easy and would give a too-good score.
- Main split: train January to August (38,477 loads), test September and October (9,523 loads).
- Two extra splits in the same position as the real task (training ends after the first month of a quarter):
  train to April → test May and June; train to July → test August and September.
- Then train again on all 10 months for the final predictions.

**Results on September and October (clean rows, 9,379 loads):**

| Model | MAE | MAPE | RMSE |
|---|---|---|---|
| Baseline 1: one rate per mile × distance | $203.69 | 9.27% | $295.92 |
| Baseline 2: lane median rate per mile × distance | $82.05 | 3.46% | $118.39 |
| LightGBM (final) | $50.44 | 2.13% | $72.28 |

With the broken prices included (9,523 loads) the model's MAE is $106.34. The broken prices add a lot of error
that no model can remove.

**What the three numbers mean.**
- MAE: the average dollar miss. "On average we are $50 off."
- MAPE: the average miss in percent. "On average we are 2.13% off."
- RMSE: like MAE, but big misses count much more. Good for spotting rare large errors.

## 7. The December chart

The chart prices one fixed load (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) for every day of December.
The file has no market_index. Because market_index is a daily market number, I take that day's median from
validation.csv (it has the December loads, but no prices). The line goes from $824.11 (1 Dec) to $869.97 (31 Dec).

- The up-and-down every week comes from market_index (busy mid-week, quiet weekends).
- The slow climb is the quarter-end rise. With market_index held fixed it goes from $833.16 to $858.26.
- What it cannot know: there is no December in training, so a real holiday effect would be missing.
  Trees also do not continue a trend.

## 8. Things I tried and dropped

| Idea | Result | Decision |
|---|---|---|
| Use quote_signal | Worse in August (MAE $83.68 vs $33.03), and Nov–Dec are like August | Dropped |
| Straight-line time trend | Better on 2 backtests, but $84.28 vs $34.90 on the third | Dropped: not stable |
| No date constraint ("free") | Average MAE over 3 backtests $42.47 vs $42.13; weak December rise | Kept the constraint |
| day_of_week and lane_count features | Almost no importance in an earlier version (market_index already carries the weekly wave) | Removed to keep it simple |

## 9. Likely interview questions (short answers)

**Why not a random split?** Validation is the future. A random split mixes future and past days, so the score is too good.

**Why did you drop quote_signal when it scores better on Sep–Oct?** September (follows price) and October (mirror image)
both carry information. November and December look like August, where it carries none. On August it made the error 2.5 times bigger.

**How do you avoid leakage in the lane premiums?** Out-of-fold: a row's premium comes only from the other 4 of 5 groups.
Validation rows use all training rows. A test checks this.

**What happens with a lane or city you never saw?** Premium = 0 (typical). The model still knows distance, equipment,
weight, market and date. When I hid 6 whole cities, the MAE was $57.80 vs $50.44 overall.

**Why LightGBM and not a neural net?** 48,000 rows of table data. Trees are strong here, fast (the whole run takes under
2 minutes), handle missing values, and are easy to explain.

**Why log(rate per mile)?** Prices of short and long loads are on one scale per mile, and the log makes errors relative.

**Your model is biased low. Why?** In all three backtests it is 0.54% to 1.46% too low. Prices drift up over the year,
and trees do not continue a trend. A straight-line fix was unstable, so I left it out and wrote it down as a limit.

**What would you do with more time?** More months of data to model the trend safely; a quantile model to give a price range;
and a check of the broken prices with the business (are they typos, or special loads?).
