"""Matplotlib charts used by the notebooks and the Gradio admin tab."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, ACCENT, ACCENT2, GRID = "#1f2933", "#7b8794", "#2563eb", "#d97706", "#e4e7eb"


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)


def weekly_total(panel: pd.DataFrame, title: str = "Weekly units sold, selected products"):
    total = panel.groupby("week")["units"].sum()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(total.index, total.values, color=ACCENT, linewidth=1.8)
    _style(ax, title, "units per week")
    fig.tight_layout()
    return fig


def split_chart(panel: pd.DataFrame, windows: dict):
    """Weekly total with the train / validation / test windows shaded."""
    fig = weekly_total(panel, "Chronological split: train / validation / test")
    ax = fig.axes[0]
    colours = {"train": "#dbeafe", "validation": "#fef3c7", "test": "#fee2e2"}
    for name, (lo, hi) in windows.items():
        ax.axvspan(lo, pd.Timestamp(hi) + pd.Timedelta(days=6), color=colours[name], alpha=0.6, label=name)
    ax.legend(frameon=False, loc="upper left")
    return fig


def test_fit(test_predictions: pd.DataFrame, sku: str | None = None):
    """Actual vs ML vs seasonal naive on the test weeks (one product or the total)."""
    df = test_predictions if sku is None else test_predictions[test_predictions["sku"] == sku]
    g = df.groupby("week")[["units", "prediction", "seasonal_naive"]].sum()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(g.index, g["units"], color=INK, linewidth=2, label="actual")
    ax.plot(g.index, g["prediction"], color=ACCENT, linewidth=2, label="ML forecast")
    ax.plot(g.index, g["seasonal_naive"], color=MUTED, linewidth=1.2, linestyle="--", label="seasonal naive")
    _style(ax, f"Test weeks: actual vs forecast ({sku or 'all products'})", "units")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def forecast_chart(panel: pd.DataFrame, forecast: pd.DataFrame, sku: str, history_weeks: int = 30):
    """Recent history plus the forecast with its 90% interval."""
    hist = panel[panel["sku"] == sku].tail(history_weeks)
    f = forecast[forecast["sku"] == sku]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(hist["week"], hist["units"], color=INK, linewidth=1.8, label="history")
    ax.plot(f["week"], f["forecast"], color=ACCENT, marker="o", linewidth=2, label="forecast")
    ax.fill_between(f["week"], f["lower"], f["upper"], color=ACCENT, alpha=0.15, label="90% interval")
    _style(ax, f"Demand forecast for {sku}", "units per week")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def negotiation_chart(rounds: pd.DataFrame, budget: float):
    """Proposed spend per agent per round against the budget."""
    pivot = rounds[rounds["agent"] != "finance"].pivot_table(index="round", columns="agent",
                                                             values="cost_gbp", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bottom = None
    colours = {"inventory": ACCENT, "workforce": ACCENT2, "sales": "#059669"}
    for agent in pivot.columns:
        ax.bar(pivot.index.astype(str), pivot[agent], bottom=bottom, label=agent, color=colours.get(agent, MUTED))
        bottom = pivot[agent] if bottom is None else bottom + pivot[agent]
    ax.axhline(budget, color="#dc2626", linestyle="--", linewidth=1.5, label="budget")
    _style(ax, "Negotiation: proposed spend by round", "GBP")
    ax.set_xlabel("round", color=MUTED)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    return fig
