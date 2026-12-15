"""Plotting functions shared by the final notebook and the poster.

Each function draws on an `ax` that the caller makes, so the notebook (report style) and
scripts/make_poster_figures.py (poster style) use the same code. Only the style differs:

    with plt.rc_context(REPORT_STYLE):   # or POSTER_STYLE
        fig, ax = plt.subplots(figsize=...)
        plot_error_bars(ax, ...)

Labels and colors come from CONFIG["models"] in the final notebook (passed in as `models_cfg`),
so a model has the same name and color in every figure.
"""
import matplotlib.pyplot as plt

from results_utils import METRICS   # metric -> axis label


# --- Styles -----------------------------------------------------------------------------

REPORT_STYLE = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

POSTER_STYLE = {
    "font.size": 20,
    "axes.titlesize": 24,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "lines.linewidth": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


# --- Models: one label and color per model, used in every figure --------------------------

MODELS = {
    "original":          {"label": "Original (paper)", "color": "#a9cdf5"},
    "replication_clock": {"label": "Replication",      "color": "#257de0"},
    "twist_2a":          {"label": "2a LSTM",          "color": "#f47230"},
    "twist_2b":          {"label": "2b Transformer",   "color": "#2a9d6f"},
    "text_few":          {"label": "LLM, few-shot",    "color": "#8e5bd0"},
    "text_zero":         {"label": "LLM, zero-shot",   "color": "#cdb5ee"},
    "baseline":          {"label": "Mean baseline",    "color": "#555555"},
}


# --- Figures ----------------------------------------------------------------------------

def plot_error_bars(ax, errors, models_cfg, order=None, metric="mae", intervals=None):
    """Bars: MAE or MSE at the last ply per model (lower is better).

    Args:
        ax: matplotlib Axes.
        errors: dict model name -> error (from results_utils.error_last_ply),
                e.g. MAE {"original": 182, "replication_clock": 208.8, ..., "baseline": 344.1}.
        models_cfg: plots.MODELS (= CONFIG["models"]); label and color per model name.
        order: list of model names to show, in this order; None = all in `errors`.
               Use it to show only part of the figure (e.g. leave out zero-shot).
        metric: "mae" or "mse" (axis label only).
        intervals: optional dict model name -> (low, high), e.g. from results_utils.bootstrap_ci;
                   drawn as error bars. Models without an interval (the paper) get none.
    """
    order = order or list(errors)
    intervals = intervals or {}
    x = range(len(order))
    values = [errors[name] for name in order]
    ax.bar(x, values, color=[models_cfg[name]["color"] for name in order], width=0.7)
    for i, name in enumerate(order):
        top = errors[name]
        if name in intervals:
            low, high = intervals[name]
            ax.errorbar(i, top, yerr=[[top - low], [high - top]], color="black", capsize=6, linewidth=1.5)
            top = high
        ax.annotate(f"{errors[name]:,.0f}", (i, top), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom")
    ax.set_xticks(x, [models_cfg[name]["label"] for name in order])
    ax.set_ylabel(METRICS[metric])
    ax.margins(y=0.12)   # room for the values on top


def plot_error_per_ply(ax, curves, models_cfg, max_ply=100, reference=None, metric="mae"):
    """Lines: MAE or MSE after each ply (live estimation).

    Args:
        ax: matplotlib Axes.
        curves: dict model name -> DataFrame (ply, error) from results_utils.error_per_ply.
        models_cfg: plots.MODELS (= CONFIG["models"]).
        max_ply: last ply shown (e.g. 40 for a zoomed poster panel).
        reference: optional dict model name -> error for horizontal lines
                   (e.g. the replication at the last ply, the mean baseline).
        metric: "mae" or "mse" (axis label only).

    A shaded band shows the 95% interval per ply (columns low, high), if the curve has them.
    """
    for name, curve in curves.items():
        curve = curve[curve["ply"] <= max_ply]
        color = models_cfg[name]["color"]
        ax.plot(curve["ply"], curve["error"], color=color, label=models_cfg[name]["label"])
        if {"low", "high"} <= set(curve.columns):
            ax.fill_between(curve["ply"], curve["low"], curve["high"], color=color, alpha=0.25, linewidth=0)
    for name, value in (reference or {}).items():
        label = models_cfg[name]["label"] + ("" if name == "baseline" else " (last ply)")
        ax.axhline(value, color=models_cfg[name]["color"], linestyle="--", linewidth=1.5, label=label)
    ax.set_xlim(1, max_ply)
    ax.set_xlabel("Ply")
    ax.set_ylabel(METRICS[metric])
    ax.legend(frameon=False)


def plot_live_llm(ax, live_errors, models_cfg, metric="mae"):
    """Lines with markers: live MAE or MSE of the LLM (zero-/few-shot) and 2a at the cut-off plies.

    Args:
        ax: matplotlib Axes.
        live_errors: DataFrame with columns model, max_plies, error (model = a key of models_cfg),
                     optional low, high (95% interval, drawn as error bars)
                     (cut-off plies 1, 5, 10, 12, 14, 16, 18, 20, 30, 40; 1,000 games).
        models_cfg: plots.MODELS (= CONFIG["models"]).
        metric: "mae" or "mse" (axis label only).
    """
    for name, curve in live_errors.groupby("model", sort=False):
        yerr = None
        if {"low", "high"} <= set(curve.columns):
            yerr = [curve["error"] - curve["low"], curve["high"] - curve["error"]]
        ax.errorbar(curve["max_plies"], curve["error"], yerr=yerr, marker="o", capsize=4,
                    color=models_cfg[name]["color"], label=models_cfg[name]["label"])
    ax.set_xlabel("Plies seen")
    ax.set_ylabel(METRICS[metric])
    ax.legend(frameon=False)
