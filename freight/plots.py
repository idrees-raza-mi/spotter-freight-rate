"""Figures for the report. Static PNGs, one axis each, direct labels."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
NEUTRAL = "#9c9c9c"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _style(ax, title: str, subtitle: str | None = None):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2, va="bottom")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)


def quote_signal_chart(check: pd.DataFrame, path) -> None:
    """Bar per month: correlation of quote_signal with the typical price."""
    check = check.sort_values("month")
    values = check["corr_with_typical"].to_numpy()
    colors = [BLUE if v > 0.5 else RED if v < -0.5 else NEUTRAL for v in values]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    x = np.arange(len(check))
    ax.bar(x, values, color=colors, width=0.62, edgecolor="white", linewidth=1)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(x, [MONTHS[m - 1] for m in check["month"]])
    ax.set_ylim(-1.15, 1.15)
    ax.set_ylabel("Correlation", color=INK_2)
    first_val = int(np.argmax(check["set"].to_numpy() == "validation"))
    ax.axvspan(first_val - 0.5, len(check) - 0.5, color="#f3f3f3", zorder=0)
    ax.text(first_val + 0.5, 1.05, "validation\n(no price given)", ha="center", va="top", fontsize=8.5, color=INK_2)
    for label, v in [("moves WITH the price", 0.93), ("mirror image", -0.93)]:
        idx = int(np.argmin(np.abs(values - v)))
        ax.annotate(label, (idx, values[idx]), xytext=(0, 6 if v > 0 else -14), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    for idx in np.flatnonzero(np.abs(values) < 0.2):
        ax.annotate("no link", (idx, 0), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    _style(ax, "quote_signal changes its meaning from month to month",
           "Correlation of quote_signal with the typical rate per mile for the load's distance and equipment")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def weekly_bias_chart(test: pd.DataFrame, predictions: dict, names: list[str], path) -> None:
    """Average signed error per week on the Sep-Oct test set (clean rows)."""
    clean = test[~test["is_outlier"]]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    for name, color in zip(names, [BLUE, ORANGE]):
        pred = predictions[name][~test["is_outlier"].to_numpy()]
        error = pd.Series((clean["posted_rate"].to_numpy() / pred - 1) * 100, index=clean["date"])
        weekly = error.resample("W-SUN").mean()
        ax.plot(weekly.index, weekly.values, color=color, linewidth=2, marker="o", markersize=5)
        ax.annotate(name.split(":")[0].replace(" (final)", ""), (weekly.index[-1], weekly.values[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.axvline(pd.Timestamp("2025-10-01"), color=NEUTRAL, linewidth=1, linestyle=":")
    ax.text(pd.Timestamp("2025-10-02"), ax.get_ylim()[1], "new quarter starts", fontsize=8.5, color=INK_2, va="top")
    ax.set_ylabel("Actual / predicted - 1 (%)", color=INK_2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    _style(ax, "Weekly bias on the Sep-Oct test set",
           "Above 0 = the model priced too low. Rows flagged as outliers are left out.")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def december_context_chart(year_line: pd.DataFrame, december_fixed: pd.DataFrame, lane_loads: pd.DataFrame, path) -> None:
    """The fixed December load priced for every day of 2025, plus real loads.

    december_fixed: the same model in December with market_index held fixed,
    so only the date effect (the quarter-end rise) is left.
    """
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
    ax.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#f3f3f3", zorder=0)
    ax.text(pd.Timestamp("2025-11-03"), 0.98, "no prices known\n(Nov-Dec)", transform=ax.get_xaxis_transform(),
            fontsize=8.5, color=INK_2, va="top")
    ax.plot(year_line["date"], year_line["predicted_rate"], color=BLUE, linewidth=2)
    ax.plot(december_fixed["date"], december_fixed["predicted_rate"], color=AQUA, linewidth=2, linestyle="--")
    ax.scatter(lane_loads["date"], lane_loads["rate_at_360"], s=34, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
    last = year_line.iloc[-1]
    ax.annotate("final model\n(submitted)", (last["date"], last["predicted_rate"]), xytext=(6, 2), textcoords="offset points",
                fontsize=9, color=INK)
    fixed_last = december_fixed.iloc[-1]
    ax.annotate("same model,\nmarket_index\nheld fixed", (fixed_last["date"], fixed_last["predicted_rate"]), xytext=(6, -34),
                textcoords="offset points", fontsize=9, color=INK)
    ax.scatter([pd.Timestamp("2025-08-06")], [0.075], s=34, color=ORANGE, edgecolor="white", linewidth=1.5,
               transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(pd.Timestamp("2025-08-11"), 0.075, "real Dry Van loads on this lane (scaled to 360 miles)",
            transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK, va="center")
    ax.set_ylabel("Rate ($)", color=INK_2)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-12"))
    _style(ax, "Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb: priced for every day of 2025",
           "Jan-Oct: market_index = that day's median in training. Nov-Dec: that day's median in validation.csv.")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
