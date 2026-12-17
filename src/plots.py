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
    "replication_noclock": {"label": "Replication, no clock", "color": "#8a8f98"},
    "twist_2a":          {"label": "2a LSTM",          "color": "#f47230"},
    "twist_2b":          {"label": "2b Transformer",   "color": "#2a9d6f"},
    "text_few":          {"label": "LLM, few-shot",    "color": "#8e5bd0"},
    "text_zero":         {"label": "LLM, zero-shot",   "color": "#cdb5ee"},
    "baseline":          {"label": "Mean baseline",    "color": "#555555"},
}


# --- Figures ----------------------------------------------------------------------------

def plot_error_bars(ax, errors, models_cfg, order=None, metric="mae", intervals=None, tests=None):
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
        tests: optional list of (first, second, label), e.g. ("twist_2a", "twist_2b", "***");
               drawn as brackets above the bars, the first test lowest.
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

    # Brackets: each one above the bars it spans (and above the brackets below it)
    step = 0.09 * max(errors.values())
    # top of each bar incl. its error bar and its value label (about 0.8 step high)
    tops = {name: max(errors[name], intervals.get(name, (0, errors[name]))[1]) + 0.8 * step for name in order}
    level = {}   # bar position -> height already used by brackets
    for first, second, label in tests or []:
        i, j = sorted((order.index(first), order.index(second)))
        y = max(max(tops[order[k]] for k in range(i, j + 1)) + 0.4 * step, *(level.get(k, 0) + step * 0.8 for k in range(i, j + 1)))
        ax.plot([i, i, j, j], [y - step * 0.25, y, y, y - step * 0.25], color="black", linewidth=1.2)
        ax.text((i + j) / 2, y, label, ha="center", va="bottom")
        for k in range(i, j + 1):
            level[k] = y + step * 0.4
    if tests:
        ax.set_ylim(top=max(level.values()) + step * 0.3)
    ax.set_xticks(x, [models_cfg[name]["label"] for name in order])
    ax.set_ylabel(METRICS[metric])
    ax.margins(y=0.12)   # room for the values on top


def plot_error_per_ply(ax, curves, models_cfg, max_ply=100, reference=None, metric="mae", note=None,
                       points=None, points_suffix="", curves_suffix=""):
    """Lines: MAE or MSE after each ply (live estimation).

    Args:
        ax: matplotlib Axes.
        curves: dict model name -> DataFrame (ply, error) from results_utils.error_per_ply.
        models_cfg: plots.MODELS (= CONFIG["models"]).
        max_ply: last ply shown (e.g. 40 for a zoomed poster panel).
        reference: optional dict model name -> error for horizontal lines
                   (e.g. the replication at the last ply, the mean baseline).
        metric: "mae" or "mse" (axis label only).
        note: optional text in the lower left corner, e.g. the t-test result
              ("2a vs. 2b (paired t-test, Holm): p < .05 at plies 1, 4–100").
        points: optional DataFrame (model, max_plies, error, low, high) of models known only at some plies
                (the LLM at the live cut-off plies): drawn as markers with error bars.
        points_suffix: added to the legend label of the points, e.g. " (1,000 games)".
        curves_suffix: added to the legend label of the lines, e.g. " (120,000 games)".
        With points, the legend and the note go outside the plot (right): the plot is full.

    A shaded band shows the 95% interval per ply (columns low, high), if the curve has them.
    """
    for name, curve in curves.items():
        curve = curve[curve["ply"] <= max_ply]
        color = models_cfg[name]["color"]
        ax.plot(curve["ply"], curve["error"], color=color, label=models_cfg[name]["label"] + curves_suffix)
        if {"low", "high"} <= set(curve.columns):
            ax.fill_between(curve["ply"], curve["low"], curve["high"], color=color, alpha=0.25, linewidth=0)
    for name, curve in (points.groupby("model", sort=False) if points is not None else []):
        curve = curve[curve["max_plies"] <= max_ply]
        yerr = [curve["error"] - curve["low"], curve["high"] - curve["error"]] if "low" in curve else None
        ax.errorbar(curve["max_plies"], curve["error"], yerr=yerr, marker="o", capsize=4, linewidth=1.5,
                    linestyle=":", color=models_cfg[name]["color"], label=models_cfg[name]["label"] + points_suffix)
    for name, value in (reference or {}).items():
        label = models_cfg[name]["label"] + ("" if name == "baseline" else " (last ply)")
        ax.axhline(value, color=models_cfg[name]["color"], linestyle="--", linewidth=1.5, label=label)
    if note and points is not None:
        ax.text(1.02, 0.30, note, transform=ax.transAxes, ha="left", va="top", fontsize="small")
    elif note:
        ax.text(0.02, 0.03, note, transform=ax.transAxes, ha="left", va="bottom", fontsize="small")
    ax.set_xlim(0 if points is not None else 1, max_ply)
    ax.set_xlabel("Ply")
    ax.set_ylabel(METRICS[metric])
    if points is not None:   # many entries: outside, so the lines stay visible
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    else:
        ax.legend(frameon=False)


def plot_live_llm(ax, live_errors, models_cfg, metric="mae", note=None, recommendation=None, factor=1.10):
    """Lines with markers: live MAE or MSE of the LLM (zero-/few-shot) and 2a at the cut-off plies.

    Args:
        ax: matplotlib Axes.
        live_errors: DataFrame with columns model, max_plies, error (model = a key of models_cfg),
                     optional low, high (95% interval, drawn as error bars)
                     (cut-off plies 1, 5, 10, 12, 14, 16, 18, 20, 30, 40; 1,000 games).
        models_cfg: plots.MODELS (= CONFIG["models"]).
        metric: "mae" or "mse" (axis label only).
        note: optional text below the legend (outside the plot, right), e.g. the t-test results.
        recommendation: optional (model name, ply, curve) from results_utils.recommended_ply: draws the
                        model's threshold (factor x final error, dashed) up to the last cut-off ply and
                        its recommended ply (dotted vertical line with a label).
        factor: the rule's factor, for the legend.
    """
    for name, curve in live_errors.groupby("model", sort=False):
        yerr = None
        if {"low", "high"} <= set(curve.columns):
            yerr = [curve["error"] - curve["low"], curve["high"] - curve["error"]]
        ax.errorbar(curve["max_plies"], curve["error"], yerr=yerr, marker="o", capsize=4,
                    color=models_cfg[name]["color"], label=models_cfg[name]["label"])
    if recommendation is not None:
        name, ply, curve = recommendation
        color, label = models_cfg[name]["color"], models_cfg[name]["label"]
        curve = curve[curve["ply"] <= live_errors["max_plies"].max()]
        ax.plot(curve["ply"], curve["threshold"], color=color, linestyle="--", linewidth=1.5,
                label=f"{label}: {factor:.2f} × final error")
        if ply is not None:
            ax.axvline(ply, color=color, linestyle=":", linewidth=2)
            ax.annotate(f"{label} good enough\nfrom ply {ply}", (ply, 0.5), xycoords=("data", "axes fraction"),
                        xytext=(8, 0), textcoords="offset points", ha="left", va="center",
                        fontsize="small", color=color)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))   # outside: the lines fill the plot
    if note:
        ax.text(1.02, 0.35, note, transform=ax.transAxes, ha="left", va="top", fontsize="small")
    ax.set_xlabel("Plies seen")
    ax.set_ylabel(METRICS[metric])


def plot_recommendation(ax, results, models_cfg, max_ply=100, metric="mae", factor=1.10):
    """Lines: error per ply of each model, its threshold (factor x its final error) and its recommended ply.

    Args:
        ax: matplotlib Axes.
        results: dict model name -> (ply, curve) from results_utils.recommended_ply.
        models_cfg: plots.MODELS (= CONFIG["models"]).
        max_ply: last ply shown (e.g. 50 to zoom in on the start of the game).
        metric: "mae" or "mse" (axis label only).
        factor: the rule's factor, for the legend.
    """
    for k, (name, (ply, curve)) in enumerate(results.items()):
        color, label = models_cfg[name]["color"], models_cfg[name]["label"]
        curve = curve[curve["ply"] <= max_ply]
        ax.plot(curve["ply"], curve["error"], color=color, label=label)
        ax.plot(curve["ply"], curve["threshold"], color=color, linestyle="--", linewidth=1.5,
                label=f"{label}: {factor:.2f} × final error")
        if ply is not None and ply <= max_ply:
            value = curve.loc[curve["ply"] == ply, "error"].item()
            ax.axvline(ply, color=color, linestyle=":", linewidth=1.5)
            ax.plot(ply, value, marker="o", markersize=10, color=color)
            ax.annotate(f"{label}: from ply {ply} ({value:.1f})", (ply, value),
                        xytext=(0.35, 0.60 + 0.15 * k), textcoords="axes fraction", ha="left", va="center",
                        fontsize="small", color=color, arrowprops={"arrowstyle": "-", "color": color, "linewidth": 1})
    ax.set_xlim(1, max_ply)
    ax.set_xlabel("Ply")
    ax.set_ylabel(METRICS[metric])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))


def plot_difference_per_ply(ax, tests, color, label, max_ply=100):
    """Line with points: paired difference in error between two models after each ply, with its 95% interval.

    Args:
        ax: matplotlib Axes.
        tests: DataFrame from results_utils.paired_test_per_ply (ply, games, difference, t, p_holm).
        color: color of the line and points (e.g. the color of the model that is subtracted from).
        label: y-axis label, e.g. "MAE 2b − 2a".
        max_ply: last ply shown.

    Filled points: significant after Holm's correction (p < .05); open points: not significant.
    """
    tests = tests[tests["ply"] <= max_ply]
    se = (tests["difference"] / tests["t"]).abs()                     # standard error of the mean difference
    ax.axhline(0, color="#8a8a8a", linewidth=1)
    ax.fill_between(tests["ply"], tests["difference"] - 1.96 * se, tests["difference"] + 1.96 * se,
                    color=color, alpha=0.2, linewidth=0, label="95% interval")
    ax.plot(tests["ply"], tests["difference"], color=color)
    significant = tests["p_holm"] < 0.05
    ax.plot(tests.loc[significant, "ply"], tests.loc[significant, "difference"], "o", color=color, markersize=4,
            label="p < .05 (Holm)")
    ax.plot(tests.loc[~significant, "ply"], tests.loc[~significant, "difference"], "o", markersize=4,
            markerfacecolor="white", markeredgecolor=color, label="not significant")
    ax.set_xlim(1, max_ply)
    ax.set_xlabel("Ply")
    ax.set_ylabel(label)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))


def plot_forest(ax, differences, colors=None):
    """Forest plot: one row per comparison, the mean difference with its 95% interval, and a line at 0.

    Args:
        ax: matplotlib Axes.
        differences: DataFrame with columns label, difference, low, high (rating points), optional d;
                     rows from top to bottom in this order.
        colors: optional list of colors, one per row (default: black).

    The value, interval and d are written to the right of the plot.
    """
    y = list(range(len(differences)))[::-1]                     # first row at the top
    colors = colors or ["black"] * len(differences)
    ax.axvline(0, color="#8a8a8a", linewidth=1)
    for k, (_, row) in zip(y, differences.iterrows()):
        color = colors[len(differences) - 1 - k]
        ax.errorbar(row["difference"], k, xerr=[[row["difference"] - row["low"]], [row["high"] - row["difference"]]],
                    fmt="o", color=color, capsize=4, markersize=6)
        text = f"{row['difference']:+.1f} [{row['low']:+.1f}, {row['high']:+.1f}]"
        if "d" in row:
            text += f",  d = {row['d']:.2f}"
        ax.annotate(text, (1.02, k), xycoords=("axes fraction", "data"), va="center", fontsize="small")
    ax.set_yticks(y, differences["label"])
    ax.set_xlabel("Difference in MAE (rating points)")


def plot_learning_curves(ax, histories, models_cfg, monitor, train_metric):
    """Lines: training (dashed) and validation (solid) MAE per epoch, with a dot at the best epoch.

    Args:
        ax: matplotlib Axes.
        histories: dict model name -> DataFrame of history.csv (one row per epoch, from epoch 0).
        models_cfg: plots.MODELS.
        monitor: validation column that chose the best epoch, e.g. "val_mae_elo" (replication,
                 last ply) or "val_mae_elo_average" (live models, all plies).
        train_metric: the matching training column, e.g. "mae_elo" or "mae_elo_average".
    """
    for name, history in histories.items():
        color, label = models_cfg[name]["color"], models_cfg[name]["label"]
        epochs = history["epoch"] + 1                       # history.csv counts from 0
        ax.plot(epochs, history[monitor], color=color, label=f"{label}, validation")
        ax.plot(epochs, history[train_metric], color=color, linestyle="--", alpha=0.7,
                label=f"{label}, training")
        best = history[monitor].idxmin()
        ax.plot(epochs[best], history.loc[best, monitor], marker="o", markersize=7, color=color)
        ax.annotate(f"{history.loc[best, monitor]:.1f}", (epochs[best], history.loc[best, monitor]),
                    xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                    fontsize="small", color=color)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (rating points)")
    ax.legend(frameon=False)


def plot_error_by_group(ax, errors, models_cfg, groups, order, metric="mae", intervals=None, group_labels=None):
    """Grouped bars: the error of every model in every group (e.g. time control), no tests.

    Args:
        ax: matplotlib Axes.
        errors: dict (group, model name) -> error, e.g. {("blitz", "twist_2a"): 205.8, ...}.
                Missing pairs are left empty.
        models_cfg: plots.MODELS; label and color per model name.
        groups: group names in the order shown on the x-axis.
        order: model names in the order of the bars within a group (and in the legend).
        metric: "mae" or "mse" (axis label only).
        intervals: optional dict (group, model name) -> (low, high), drawn as error bars.
        group_labels: optional dict group -> tick label (e.g. with the number of games).
    """
    intervals = intervals or {}
    width = 0.85 / len(order)
    for k, name in enumerate(order):
        xs, values, lows, highs = [], [], [], []
        for g, group in enumerate(groups):
            if (group, name) not in errors:
                continue
            value = errors[(group, name)]
            low, high = intervals.get((group, name), (value, value))
            xs.append(g + (k - (len(order) - 1) / 2) * width)
            values.append(value)
            lows.append(value - low)
            highs.append(high - value)
        ax.bar(xs, values, width=width, color=models_cfg[name]["color"], label=models_cfg[name]["label"])
        if any(lows) or any(highs):
            ax.errorbar(xs, values, yerr=[lows, highs], fmt="none", color="black", capsize=2, linewidth=1)
    group_labels = group_labels or {}
    ax.set_xticks(range(len(groups)), [group_labels.get(group, group) for group in groups])
    ax.set_ylabel(METRICS[metric])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
