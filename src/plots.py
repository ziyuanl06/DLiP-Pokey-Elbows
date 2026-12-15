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

    TODO:
        1. Bars in `order`, colors from models_cfg.
        2. Value on top of each bar (rounded to whole points).
        3. y label "MAE (rating points)"; x tick labels = models_cfg[name]["label"].
    """
    raise NotImplementedError


def plot_mae_per_ply(ax, curves, models_cfg, max_ply=100, reference=None):
    """Lines: MAE after each ply (live estimation).

    Args:
        ax: matplotlib Axes.
        curves: dict model name -> DataFrame (ply, mae) from results_utils.mae_per_ply.
        models_cfg: CONFIG["models"].
        max_ply: last ply shown (e.g. 40 for a zoomed poster panel).
        reference: optional dict label -> MAE for horizontal lines
                   (e.g. the replication at the last ply, the mean baseline).

    TODO:
        1. One line per model, color and label from models_cfg.
        2. Dashed horizontal lines for `reference`, labelled.
        3. x label "Ply", y label "MAE (rating points)", legend.
    """
    raise NotImplementedError


def plot_live_llm(ax, live_mae, models_cfg):
    """Lines with markers: live MAE of the LLM (zero-/few-shot) and 2a at the cut-off plies.

    Args:
        ax: matplotlib Axes.
        live_mae: DataFrame with columns model, max_plies, mae
                  (cut-off plies 1, 5, 10, 12, 14, 16, 18, 20, 30, 40; 1,000 games).
        models_cfg: CONFIG["models"].

    TODO:
        1. One line per model, markers at the cut-off plies.
        2. x label "Plies seen", y label "MAE (rating points)", legend.
    """
    raise NotImplementedError
