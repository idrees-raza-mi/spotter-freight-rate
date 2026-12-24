"""Optional: python experiments.py  (about 1-2 minutes)

The checks behind two design choices. train.py does not need this file.

A. How date features may combine inside the trees ("calendar mode").
   Three backtests. Two of them copy the real task exactly: training ends
   after the FIRST month of a quarter, and we predict months 2 and 3
   (like Jan-Oct -> Nov-Dec).
   We also try a straight-line time trend, and keep it only if it helps.

B. The quarter-end rise each calendar mode learns, quarter by quarter. This
   matters for the December chart, where no prices exist.

C. quote_signal. In Nov-Dec it has no link to price (see train.py). August
   is the only training month like that, so we test on August.

Writes reports/experiments.json and reports/experiments.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from freight import config
from freight.data import OutlierRule, clean_inputs, drop_training_outliers
from freight.metrics import all_metrics
from freight.models import GradientBoostingModel
from freight.pipeline import load_all

MARKET_INDEX_FIXED = 0.95

SPLITS = [
    ("Train Jan-Aug, test Sep-Oct (main split)", "2025-09-01", "2025-11-01"),
    ("Train Jan-Apr, test May-Jun (like the real task)", "2025-05-01", "2025-07-01"),
    ("Train Jan-Jul, test Aug-Sep (like the real task)", "2025-08-01", "2025-10-01"),
]


class TrendModel(GradientBoostingModel):
    """Same model, plus a straight-line time trend taken out before training."""

    @staticmethod
    def _days(frame):
        return (frame["date"] - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float)

    def _target(self, train):
        y = super()._target(train)
        residual = y - self.features_.base_.predict(train)
        self.slope_ = float(np.polyfit(self._days(train), residual, 1)[0])
        return y - self.slope_ * self._days(train)

    def _offset(self, frame):
        return self.slope_ * self._days(frame)


def run(model_factory, train, start, end) -> dict:
    fit_part = train[train["date"] < start]
    test = train[(train["date"] >= start) & (train["date"] < end)]
    fit_clean, _ = drop_training_outliers(fit_part)
    clean = ~OutlierRule().fit(fit_part).flag(test).to_numpy()
    pred = model_factory().fit(fit_clean).predict(test)
    y = test["posted_rate"].to_numpy()
    result = all_metrics(y[clean], pred[clean])
    result["bias_pct"] = round(float(np.mean(y[clean] / pred[clean] - 1) * 100), 2)
    return result


def main() -> None:
    train = load_all()["train"]
    variants = {
        "Free (no constraint)": lambda: GradientBoostingModel(calendar_mode="free"),
        "Date x equipment only (final)": lambda: GradientBoostingModel(calendar_mode="by_equipment"),
        "Date x equipment only + straight-line trend": lambda: TrendModel(calendar_mode="by_equipment"),
    }
    calendar = []
    for split, start, end in SPLITS:
        for name, factory in variants.items():
            print(f"{split} | {name}")
            calendar.append({"split": split, "variant": name, **run(factory, train, start, end)})

    quote = []
    for name, factory in {
        "Final model (no quote_signal)": lambda: GradientBoostingModel(),
        "Final model + quote_signal": lambda: GradientBoostingModel(use_quote_signal=True),
    }.items():
        print(f"August test | {name}")
        quote.append({"split": "Train Jan-Jul, test Aug", "variant": name, **run(factory, train, "2025-08-01", "2025-09-01")})

    # B. The rise each model learned in the last month of every quarter, for the
    # December chart load with market_index held fixed (trained on all Jan-Oct).
    train_clean, _ = drop_training_outliers(train)
    ramps = []
    for name in ["Free (no constraint)", "Date x equipment only (final)"]:
        model = variants[name]().fit(train_clean)
        for quarter, month in [(1, 3), (2, 6), (3, 9), (4, 12)]:
            days = pd.date_range(f"2025-{month:02d}-01", periods=28)
            frame = clean_inputs(pd.DataFrame({"pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360.0,
                                               "equipment": "Dry Van", "weight": 32000.0, "date": days}))
            frame["market_index"] = MARKET_INDEX_FIXED
            pred = model.predict(frame)
            ramps.append({"variant": name, "quarter": quarter, "day_1": round(float(pred[0]), 2),
                          "day_28": round(float(pred[-1]), 2), "rise_pct": round(float(pred[-1] / pred[0] - 1) * 100, 2)})

    averages = pd.DataFrame(calendar).groupby("variant", sort=False)["mae"].mean().round(2)
    (config.REPORTS_DIR / "experiments.json").write_text(json.dumps(
        {"calendar": calendar, "calendar_average_mae": averages.to_dict(), "quote_signal_august": quote,
         "quarter_end_rise": ramps}, indent=2))
    lines = ["# Experiments (written by experiments.py, do not edit by hand)", "",
             "Clean test rows only (flagged outliers left out). Bias > 0 means predictions are too low.", "",
             "## A. Date features", "", "| Split | Variant | Rows | MAE ($) | MAPE | RMSE ($) | Bias |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['split']} | {r['variant']} | {r['rows']} | {r['mae']:.2f} | {r['mape']:.2f}% | {r['rmse']:.2f} | {r['bias_pct']:+.2f}% |" for r in calendar]
    lines += ["", "Average MAE over the 3 splits:", ""] + [f"- {name}: ${value:.2f}" for name, value in averages.items()]
    lines += ["", "## B. Quarter-end rise learned by the model (trained on all Jan-Oct)", "",
              f"December chart load, market_index held at {MARKET_INDEX_FIXED}. Price on day 1 and day 28 of the "
              "last month of each quarter (Mar, Jun, Sep, Dec).", "",
              "| Variant | Quarter | Day 1 ($) | Day 28 ($) | Rise |", "|---|---|---|---|---|"]
    lines += [f"| {r['variant']} | Q{r['quarter']} | {r['day_1']:.2f} | {r['day_28']:.2f} | {r['rise_pct']:+.2f}% |" for r in ramps]
    lines += ["", "## C. quote_signal on August (the month where it has no link to price, like Nov-Dec)", "",
              "| Split | Variant | Rows | MAE ($) | MAPE | RMSE ($) | Bias |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['split']} | {r['variant']} | {r['rows']} | {r['mae']:.2f} | {r['mape']:.2f}% | {r['rmse']:.2f} | {r['bias_pct']:+.2f}% |" for r in quote]
    (config.REPORTS_DIR / "experiments.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
