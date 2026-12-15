"""Plotting functions shared by the final notebook and the poster.

Each function draws on an `ax` that the caller makes, so the notebook (report style) and
scripts/make_poster_figures.py (poster style) use the same code. Only the style differs:

    with plt.rc_context(REPORT_STYLE):   # or POSTER_STYLE
        fig, ax = plt.subplots(figsize=...)
        plot_mae_bars(ax, ...)

Labels and colors come from CONFIG["models"] in the final notebook (passed in as `models_cfg`),
so a model has the same name and color in every figure.
"""
import matplotlib.pyplot as plt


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

def plot_mae_bars(ax, mae, models_cfg, order=None):
    """Bars: MAE at the last ply per model (lower is better).

    Args:
        ax: matplotlib Axes.
        mae: dict model name -> MAE in rating points (from results_utils.mae_last_ply),
             e.g. {"original": 182, "replication_clock": 208.8, ..., "baseline": 344.1}.
        models_cfg: CONFIG["models"]; label and color per model name.
        order: list of model names to show, in this order; None = all in `mae`.
               Use it to show only part of the figure (e.g. leave out zero-shot).
    """
    order = order or list(mae)
    x = range(len(order))
    bars = ax.bar(x, [mae[name] for name in order], color=[models_cfg[name]["color"] for name in order], width=0.7)
    ax.bar_label(bars, labels=[f"{mae[name]:.0f}" for name in order], padding=3)
    ax.set_xticks(x, [models_cfg[name]["label"] for name in order])
    ax.set_ylabel("MAE (rating points)")
    ax.margins(y=0.12)   # room for the values on top


def plot_mae_per_ply(ax, curves, models_cfg, max_ply=100, reference=None):
    """Lines: MAE after each ply (live estimation).

    Args:
        ax: matplotlib Axes.
        curves: dict model name -> DataFrame (ply, mae) from results_utils.mae_per_ply.
        models_cfg: plots.MODELS (= CONFIG["models"]).
        max_ply: last ply shown (e.g. 40 for a zoomed poster panel).
        reference: optional dict model name -> MAE for horizontal lines
                   (e.g. the replication at the last ply, the mean baseline).
    """
    for name, curve in curves.items():
        curve = curve[curve["ply"] <= max_ply]
        ax.plot(curve["ply"], curve["mae"], color=models_cfg[name]["color"], label=models_cfg[name]["label"])
    for name, value in (reference or {}).items():
        label = models_cfg[name]["label"] + ("" if name == "baseline" else " (last ply)")
        ax.axhline(value, color=models_cfg[name]["color"], linestyle="--", linewidth=1.5, label=label)
    ax.set_xlim(1, max_ply)
    ax.set_xlabel("Ply")
    ax.set_ylabel("MAE (rating points)")
    ax.legend(frameon=False)


def plot_live_llm(ax, live_mae, models_cfg):
    """Lines with markers: live MAE of the LLM (zero-/few-shot) and 2a at the cut-off plies.

    Args:
        ax: matplotlib Axes.
        live_mae: DataFrame with columns model, max_plies, mae (model = a key of models_cfg)
                  (cut-off plies 1, 5, 10, 12, 14, 16, 18, 20, 30, 40; 1,000 games).
        models_cfg: plots.MODELS (= CONFIG["models"]).
    """
    for name, curve in live_mae.groupby("model", sort=False):
        ax.plot(curve["max_plies"], curve["mae"], marker="o", color=models_cfg[name]["color"],
                label=models_cfg[name]["label"])
    ax.set_xlabel("Plies seen")
    ax.set_ylabel("MAE (rating points)")
    ax.legend(frameon=False)
