"""One command: python train.py

1. Test the approach: train on Jan-Aug, test on Sep-Oct (baselines + model).
2. Check unseen lanes and cities on purpose (cold start).
3. Check quote_signal month by month.
4. Train the final model on all of Jan-Oct.
5. Write validation_predictions.csv and fill data/december_chart_inputs.csv.
6. Save metrics (reports/metrics.json, reports/summary.md) and figures.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from freight import config, plots
from freight.data import clean_inputs
from freight.pipeline import (
    cold_start_checks,
    data_facts,
    december_frame,
    fit_final_models,
    load_all,
    quote_signal_check,
    time_split_evaluation,
    write_december_predictions,
    write_validation_predictions,
)

FINAL = "LightGBM model (final)"


def table(rows: list[tuple], header: tuple) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(m: dict) -> tuple:
    return (m["rows"], f"{m['mae']:.2f}", f"{m['mape']:.2f}%", f"{m['rmse']:.2f}") if m.get("rows") else (0, "-", "-", "-")


def year_line(model, train: pd.DataFrame, validation: pd.DataFrame, fallback_mi: float) -> pd.DataFrame:
    """The fixed December load, priced for every day of 2025 (for the figure)."""
    days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    frame = pd.DataFrame({"pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360.0,
                          "equipment": "Dry Van", "weight": 32000.0, "date": days})
    frame = clean_inputs(frame)
    day_mi = pd.concat([train.groupby("date")["market_index"].median(),
                        validation.groupby("date")["market_index"].median()])
    frame["market_index"] = frame["date"].map(day_mi).fillna(fallback_mi)
    frame["predicted_rate"] = model.predict(frame)
    return frame


def main() -> None:
    started = time.time()
    np.random.seed(config.SEED)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all()
    train, validation = data["train"], data["validation"]
    print(f"Loaded {len(train):,} training rows and {len(validation):,} validation rows.")

    facts = data_facts(train, validation)
    print("Step 1/5: time split (train Jan-Aug, test Sep-Oct) ...")
    split = time_split_evaluation(train)
    print("Step 2/5: cold-start checks (hidden lanes and cities) ...")
    cold = cold_start_checks(train)
    print("Step 3/5: quote_signal check ...")
    qs = quote_signal_check(train, validation)
    print("Step 4/5: final model on all of Jan-Oct ...")
    final = fit_final_models(train)
    preds = write_validation_predictions(final["final"], validation)
    dec_raw, dec_frame = december_frame(data["fallback_market_index"], validation)
    december = write_december_predictions(final["final"], dec_raw, dec_frame)
    fixed_mi = float(dec_frame["market_index"].median())
    december_fixed = dec_frame.assign(market_index=fixed_mi)
    december_fixed["predicted_rate"] = final["final"].predict(december_fixed)
    december_no_market = final["no_market"].predict(dec_frame)

    print("Step 5/5: figures and metrics ...")
    plots.quote_signal_chart(qs, config.FIGURES_DIR / "quote_signal_by_month.png")
    plots.weekly_bias_chart(split["test"], split["predictions"], [FINAL, "Baseline 2: lane rate per mile x distance"],
                            config.FIGURES_DIR / "weekly_bias_test.png")
    lane_loads = final["train_clean"].query("lane == 'Lexington -> Fort Wayne' and equipment == 'Dry Van'").copy()
    lane_loads["rate_at_360"] = lane_loads["posted_rate"] / lane_loads["distance"] * 360
    lane_loads = lane_loads.sort_values("date")
    plots.december_context_chart(year_line(final["final"], train, validation, data["fallback_market_index"]),
                                 december_fixed, lane_loads, config.FIGURES_DIR / "december_context.png")

    val_lane_seen = validation["lane"].isin(set(final["train_clean"]["lane"]))
    known_cities = set(final["train_clean"]["pickup"]) | set(final["train_clean"]["delivery"])
    val_new_city = ~(validation["pickup"].isin(known_cities) & validation["delivery"].isin(known_cities))
    metrics = {
        "data_facts": facts,
        "time_split": split["result"],
        "cold_start": cold,
        "quote_signal_by_month": [{k: v for k, v in r.items() if pd.notna(v)} for r in qs.to_dict(orient="records")],
        "final": {
            "training_rows": int(len(train)),
            "training_rows_dropped_as_outliers": final["dropped"],
            "validation_rows": int(len(preds)),
            "validation_rows_unseen_lane": int((~val_lane_seen).sum()),
            "validation_rows_with_new_city": int(val_new_city.sum()),
            "validation_prediction_min": float(preds["predicted_rate"].min()),
            "validation_prediction_max": float(preds["predicted_rate"].max()),
            "feature_importance_gain": final["final"].feature_importance().round(4).to_dict(),
        },
        "december": {
            "submitted": december[["date", "predicted_rate"]].assign(date=lambda d: d["date"].astype(str)).to_dict(orient="records"),
            "market_index_used": dec_frame["market_index"].round(4).tolist(),
            "market_index_fixed_value": round(fixed_mi, 4),
            "with_market_index_fixed": [round(v, 2) for v in december_fixed["predicted_rate"]],
            "model_without_market_index": [round(float(v), 2) for v in december_no_market],
        },
        "seconds": round(time.time() - started, 1),
    }
    config.METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    write_summary(metrics)
    print((config.REPORTS_DIR / "summary.md").read_text())
    print(f"Wrote {config.PREDICTIONS_FILE.name} and filled data/{config.DECEMBER_FILE.name}.")
    print(f"Done in {metrics['seconds']} s. Next: python score.py --predictions validation_predictions.csv "
          "--december-predictions data/december_chart_inputs.csv")


def write_summary(m: dict) -> None:
    ts = m["time_split"]
    rows_clean = [(name,) + fmt(v["clean_rows"]) for name, v in ts["models"].items()]
    rows_all = [(name,) + fmt(v["all_rows"]) for name, v in ts["models"].items()]
    rows_lane = []
    for name, v in ts["models"].items():
        rows_lane.append((name, "seen lane") + fmt(v["seen_lane_clean"]))
        rows_lane.append((name, "unseen lane") + fmt(v["unseen_lane_clean"]))
    rows_month = [(name, "Sep") + fmt(v["september_clean"]) for name, v in ts["models"].items()]
    rows_month += [(name, "Oct") + fmt(v["october_clean"]) for name, v in ts["models"].items()]
    cold = m["cold_start"]
    rows_cold = []
    for case, label in [("hidden_lanes_15pct", "15% of lanes hidden"), ("hidden_cities_6", "6 cities hidden")]:
        for name, v in cold[case].items():
            rows_cold.append((label, name) + fmt(v))
    rows_qs = [(r["month"], r["set"], r.get("corr_with_rate", "-"), r["corr_with_typical"])
               for r in m["quote_signal_by_month"]]
    dec = pd.DataFrame(m["december"]["submitted"])
    f = m["final"]
    header = ("Model", "Rows", "MAE ($)", "MAPE", "RMSE ($)")
    d = m["data_facts"]
    text = [
        "# Results (written by train.py, do not edit by hand)",
        "",
        "## Data facts (raw files, before cleaning unless noted)",
        f"- Training: {d['train_rows']:,} rows, {d['train_dates'][0]} to {d['train_dates'][1]}. "
        f"Validation: {d['validation_rows']:,} rows, {d['validation_dates'][0]} to {d['validation_dates'][1]}.",
        f"- Correlation of posted_rate with distance: {d['corr_rate_distance']}.",
        f"- Weight below zero: {d['weight_negative']['train']} training rows, {d['weight_negative']['validation']} validation rows "
        f"(lowest {d['weight_min']:,.0f}). Weight missing: {d['weight_missing']['train']} training, {d['weight_missing']['validation']} validation.",
        f"- market_index missing: {d['market_index_missing']['train']} training, {d['market_index_missing']['validation']} validation. "
        f"Spread inside one day: {d['market_index_spread_within_day']}; spread between days: {d['market_index_spread_between_days']}. "
        f"Every December day has at least {d['validation_loads_per_december_day_min']} validation loads.",
        f"- posted_rate from ${d['rate_min']:,.2f} to ${d['rate_max']:,.2f}. Outlier rule drops {d['outliers_dropped']} training rows: "
        f"{d['outliers_too_high']} too high ({d['outlier_ratio_range_high'][0]}x to {d['outlier_ratio_range_high'][1]}x the typical "
        f"rate per mile), {d['outliers_too_low']} too low ({d['outlier_ratio_range_low'][0]}x to {d['outlier_ratio_range_low'][1]}x). "
        f"Normal rows: 98% sit between {d['normal_ratio_p01_p99'][0]}x and {d['normal_ratio_p01_p99'][1]}x.",
        f"- Coordinates: at most {d['coordinate_pairs_per_city_max']} coordinate pair per city, so lat/lon add nothing beyond the city name.",
        f"- Cities: {d['cities_train']} in training, {d['cities_validation']} in validation. New in validation: {', '.join(d['new_cities'])}.",
        "- Median rate per mile by equipment (clean rows): "
        + ", ".join(f"{k} ${v:.2f}" for k, v in d["median_rpm_by_equipment"].items()) + ".",
        "- Median rate per mile by distance (clean rows): "
        + ", ".join(f"{k} ${v:.2f}" for k, v in d["median_rpm_by_distance"].items()) + ".",
        "- Price rise from the first 10 days to the last 10 days of the last month of a quarter "
        "(vs the typical price for distance and equipment): "
        + ", ".join(f"{k} {v:+.2f}%" for k, v in d["quarter_end_rise_pct"].items()) + ".",
        "",
        f"Time split: fit on {ts['fit_rows']:,} Jan-Aug rows ({ts['fit_rows_dropped_as_outliers']} dropped as outliers), "
        f"test on {ts['test_rows']:,} Sep-Oct rows ({ts['test_rows_flagged_as_outliers']} flagged as outliers, "
        f"{ts['test_rows_unseen_lane']} on lanes not seen in Jan-Aug).",
        "",
        "## Sep-Oct test, clean rows (flagged outliers left out)",
        table(rows_clean, header),
        "",
        "## Sep-Oct test, all rows (outliers included)",
        table(rows_all, header),
        "",
        "## Seen vs unseen lanes (clean rows)",
        table(rows_lane, ("Model", "Lanes") + header[1:]),
        "",
        "## By month (clean rows)",
        table(rows_month, ("Model", "Month") + header[1:]),
        "",
        f"## Cold start: lanes or cities hidden from training on purpose (hidden cities: {', '.join(cold['hidden_cities'])})",
        table(rows_cold, ("Case", "Model") + header[1:]),
        "",
        "## quote_signal by month (correlation)",
        table(rows_qs, ("Month", "Set", "With real rate per mile", "With typical rate per mile")),
        "",
        "## Final model",
        f"- Trained on {f['training_rows'] - f['training_rows_dropped_as_outliers']:,} rows "
        f"({f['training_rows_dropped_as_outliers']} of {f['training_rows']:,} dropped as outliers).",
        f"- Validation: {f['validation_rows']:,} predictions, from ${f['validation_prediction_min']:,.2f} "
        f"to ${f['validation_prediction_max']:,.2f}. {f['validation_rows_unseen_lane']:,} rows are on lanes "
        f"not in training, {f['validation_rows_with_new_city']:,} rows touch a city not in training.",
        "- Feature importance (share of gain): "
        + ", ".join(f"{k} {v:.1%}" for k, v in f["feature_importance_gain"].items()),
        "",
        "## December chart",
        f"- First day {dec['date'].iloc[0]}: ${dec['predicted_rate'].iloc[0]:,.2f}. "
        f"Last day {dec['date'].iloc[-1]}: ${dec['predicted_rate'].iloc[-1]:,.2f}.",
        f"- Lowest ${dec['predicted_rate'].min():,.2f} ({dec.loc[dec['predicted_rate'].idxmin(), 'date']}), "
        f"highest ${dec['predicted_rate'].max():,.2f} ({dec.loc[dec['predicted_rate'].idxmax(), 'date']}).",
        f"- Same model, market_index held at {m['december']['market_index_fixed_value']}: "
        f"${m['december']['with_market_index_fixed'][0]:,.2f} on Dec 1, "
        f"${m['december']['with_market_index_fixed'][-1]:,.2f} on Dec 31 "
        f"(average day-to-day move ${np.abs(np.diff(m['december']['with_market_index_fixed'])).mean():,.2f}).",
        f"- Separate model trained without market_index: from ${min(m['december']['model_without_market_index']):,.2f} "
        f"to ${max(m['december']['model_without_market_index']):,.2f} "
        f"(average day-to-day move ${np.abs(np.diff(m['december']['model_without_market_index'])).mean():,.2f}).",
        f"- Submitted line: average day-to-day move "
        f"${np.abs(np.diff([r['predicted_rate'] for r in m['december']['submitted']])).mean():,.2f}.",
        "",
        f"Run time: {m['seconds']} s.",
        "",
    ]
    (config.REPORTS_DIR / "summary.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
