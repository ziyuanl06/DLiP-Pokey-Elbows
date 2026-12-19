"""Make the poster figures from the saved results, in poster style, as PNG (300 dpi).

    conda activate rating_env
    python scripts/make_poster_figures.py --list                       # show the figures
    python scripts/make_poster_figures.py                              # all figures, MAE, all games
    python scripts/make_poster_figures.py --only bars                  # one figure
    python scripts/make_poster_figures.py --metric mse                 # MSE instead of MAE
    python scripts/make_poster_figures.py --time-control blitz         # only blitz games
    python scripts/make_poster_figures.py --dpi 600 --format jpg       # other resolution or format

Input (in git): results/final/, results/llm_v1/. No model is run; takes seconds.
Output: results/poster/<figure>_<metric>[_<time control>].<format>, e.g. bars_mae.png, per_ply_mse_blitz.png
(300 dpi: about 28 x 15 cm in print at full sharpness; use --dpi 600 for larger, or --format pdf for vector).

Error bars: 95% intervals of the mean. Bars and the live figure: percentile bootstrap over games
(2,000 draws, seed 2303, as in notebooks 2 and 3); per ply: mean ± 1.96 SE. The paper's bar has none
(only its mean is published). All figures: about 10 seconds.

Paired t-tests on the error per game (same games for both models), Holm-corrected within each figure,
as in notebooks 2 and 3: * p < .05, ** p < .01, *** p < .001, n.s. not significant.
    bars       the pairs in BAR_TESTS (pairs with an LLM: only the LLM's games)
    per_ply    2a vs. 2b after every ply (Holm over the 100 plies) and each LLM variant vs. 2a: note in the lower left
    live_llm   each LLM variant vs. 2a at every cut-off ply (Holm over all of them): note below the legend

Recommendation (notebook 2, Section 7): the first ply t from which MAE(t) <= 1.10 x MAE_final(t) at every
later ply; MAE_final(t) = the MAE of the games still running at t, at their own last ply.

With --time-control, the title gives the number of games: small time controls (ultrabullet:
863 test games, about 70 LLM games) give noisy numbers.

The figures use the same functions as notebooks/final_notebook.ipynb (src/plots.py,
src/results_utils.py), so the poster shows the same numbers as the report.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no window; only files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
import plots           # noqa: E402
import results_utils   # noqa: E402
from run_utils import TIME_CATEGORIES   # noqa: E402

FINAL_DIR = REPO_ROOT / "results" / "final"
LLM_DIR = REPO_ROOT / "results" / "llm_v1"
OUT_DIR = REPO_ROOT / "results" / "poster"

MODELS_CFG = plots.MODELS   # the same labels and colors as in the final notebook

# Tests shown as brackets in the bar figure (paired t-tests, Holm over these): change freely
BAR_TESTS = [("replication_clock", "twist_2a"), ("twist_2a", "twist_2b"),
             ("text_few", "text_zero"), ("text_few", "baseline")]


def title(time_category, n_games):
    """Figure title: time control and number of games; None (no title) for all games."""
    return None if time_category is None else f"{time_category.capitalize()} (n = {n_games:,} games)"


def fig_bars(data, metric="mae", time_category=None):
    """Bars: error at the last ply of all models (paper and replication: up to 120,000 test games; LLM: up to 10,000)."""
    test_games = data["test_games"]
    ids = test_games["game_id"]
    per_game = {"replication_clock": pd.Series(results_utils.game_errors(data["replication_clock"], test_games, metric), index=ids)}
    for name in ["twist_2a", "twist_2b"]:
        pred = results_utils.last_ply(data[name], test_games)
        per_game[name] = pd.Series(results_utils.game_errors(pred, test_games, metric), index=ids)

    answers = results_utils.load_llm_answers(LLM_DIR)
    answers = answers[answers["game_id"].isin(test_games["game_id"])]   # only the selected time control
    true = test_games.set_index("game_id")[["white_true", "black_true"]]
    for variant, rows in answers.groupby("variant"):
        diff = rows[["white", "black"]].to_numpy() - true.loc[rows["game_id"]].to_numpy()
        per_game[variant] = pd.Series(results_utils.error(diff, metric).mean(axis=1), index=rows["game_id"].to_numpy())

    baseline = np.full((len(test_games), 2), results_utils.train_mean())
    per_game["baseline"] = pd.Series(results_utils.game_errors(baseline, test_games, metric), index=ids)

    errors = {"original": results_utils.paper_error(time_category, metric)["original"]}
    errors.update({name: float(values.mean()) for name, values in per_game.items()})
    intervals = {name: results_utils.bootstrap_ci(values) for name, values in per_game.items()}

    # Paired t-tests on the games both models have (with an LLM: the LLM's games), Holm over BAR_TESTS
    tests = pd.DataFrame([{"first": a, "second": b, **results_utils.paired_test(per_game[a], per_game[b])}
                          for a, b in BAR_TESTS])
    tests["p_holm"] = results_utils.holm_correction(tests["p"])
    print(tests.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(13, 7.5))
    plots.plot_error_bars(ax, errors, MODELS_CFG, metric=metric, intervals=intervals,
                          tests=[(r.first, r.second, results_utils.stars(r.p_holm)) for r in tests.itertuples()],
                          order=["original", "replication_clock", "twist_2a", "twist_2b", "text_few", "text_zero", "baseline"])
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")   # name ends at its bar
    n_llm = answers["game_id"].nunique()
    ax.set_title("MAE in Rating Points After the Whole Game" +
                 ("" if time_category is None else
                  f"\n{time_category.capitalize()} (n = {len(test_games):,} games; LLM: {n_llm:,})"), pad=20)
    return fig


def live_llm(data, metric="mae"):
    """LLM (live part) and 2a on the same (game, ply) pairs: errors with 95% intervals, and the t-tests vs. 2a.

    Returns:
        live_errors: DataFrame model, max_plies, error, low, high (models twist_2a, twist_2b, text_few, text_zero;
                     2b only for comparison: the planned tests are each LLM variant vs. 2a, as in notebook 3)
        tests:       DataFrame model, max_plies, games, difference, t, p, d, p_holm (each LLM variant vs. 2a)
        baseline:    error of the mean baseline on the same pairs
        n_games:     number of live games
    """
    test_games = data["test_games"]
    answers = results_utils.load_llm_answers(LLM_DIR, live=True)
    answers = answers[answers["game_id"].isin(test_games["game_id"])].copy()   # only the selected time control
    row = pd.Series(np.arange(len(test_games)), index=test_games["game_id"])   # game_id -> row in the npz
    rows, plies = row.loc[answers["game_id"]].to_numpy(), answers["max_plies"].to_numpy()
    true = results_utils.true_ratings(test_games)[rows]

    # error per (game, ply): White and Black averaged; 2a and the baseline on the same (game, ply) pairs as the LLM
    answers["error"] = results_utils.error(answers[["white", "black"]].to_numpy() - true, metric).mean(axis=1)
    answers["error_2a"] = results_utils.error(data["twist_2a"][rows, plies - 1] - true, metric).mean(axis=1)
    answers["error_2b"] = results_utils.error(data["twist_2b"][rows, plies - 1] - true, metric).mean(axis=1)
    answers["error_base"] = results_utils.error(results_utils.train_mean() - true, metric).mean(axis=1)

    few = answers[answers["variant"] == "text_few"]   # one row per (game, ply)
    zero = answers[answers["variant"] == "text_zero"]
    rows = []
    for model, table, column in [("twist_2a", few, "error_2a"), ("twist_2b", few, "error_2b"),
                                 ("text_few", few, "error"), ("text_zero", zero, "error")]:
        for plies_seen, group in table.groupby("max_plies"):
            low, high = results_utils.bootstrap_ci(group[column])
            rows.append({"model": model, "max_plies": plies_seen, "error": group[column].mean(), "low": low, "high": high})

    # Each LLM variant vs. 2a at every cut-off ply (same games and plies), Holm over all these tests
    tests = pd.DataFrame([{"model": model, "max_plies": plies_seen, **results_utils.paired_test(group["error"], group["error_2a"])}
                          for model, table in [("text_few", few), ("text_zero", zero)]
                          for plies_seen, group in table.groupby("max_plies")])
    tests["p_holm"] = results_utils.holm_correction(tests["p"])
    return pd.DataFrame(rows), tests, few["error_base"].mean(), answers["game_id"].nunique()


def llm_note(tests):
    """The t-tests of each LLM variant vs. 2a, one line per variant."""
    return "\n".join(f"{MODELS_CFG[model]['label']} vs. 2a: {results_utils.significance_note(group, 'max_plies')}"
                     for model, group in tests.groupby("model", sort=False))


def fig_per_ply(data, metric="mae", time_category=None):
    """Lines: error per ply of 2a and 2b (up to 120,000 test games), the LLM at the live cut-off plies (up to 1,000), references."""
    test_games = data["test_games"]
    curves = {name: results_utils.error_per_ply(data[name], test_games, metric=metric) for name in ["twist_2a", "twist_2b"]}
    baseline = np.full((len(test_games), 2), results_utils.train_mean())
    reference = {"replication_clock": results_utils.error_last_ply(data["replication_clock"], test_games, metric),
                 "baseline": results_utils.error_last_ply(baseline, test_games, metric)}
    tests = results_utils.paired_test_per_ply(data["twist_2a"], data["twist_2b"], test_games, metric=metric)

    live_errors, llm_tests, _, n_live = live_llm(data, metric)
    points = live_errors[~live_errors["model"].isin(["twist_2a", "twist_2b"])]   # 2a and 2b are already lines

    note = ("Paired t-tests, Holm:\n2a vs. 2b: " + results_utils.significance_note(tests) + "\n" + llm_note(llm_tests))
    fig, ax = plt.subplots(figsize=(14, 6.5))
    plots.plot_error_per_ply(ax, curves, MODELS_CFG, max_ply=100, reference=reference, metric=metric, note=note,
                             points=points, points_suffix=f" ({n_live:,} games)",
                             curves_suffix=f" ({len(test_games):,} games)")
    ax.set_title(title(time_category, len(test_games)))
    return fig


def fig_live_llm(data, metric="mae", time_category=None):
    """Lines: live error of the LLM vs. 2a at the cut-off plies (up to 1,000 games), with 2a's recommended ply (MAE only)."""
    live_errors, _, baseline, n_live = live_llm(data, metric)   # poster: no t-test note
    # The recommendation of 2a (10 % rule, MAE, all test games of the selection), as in fig_recommendation
    ply, curve = results_utils.recommended_ply(data["twist_2a"], data["test_games"])
    recommendation = ("twist_2a", ply, curve) if metric == "mae" else None   # the rule is defined for the MAE

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axhline(baseline, color=MODELS_CFG["baseline"]["color"], linestyle="--", linewidth=1.5,
               label=MODELS_CFG["baseline"]["label"])
    plots.plot_live_llm(ax, live_errors, MODELS_CFG, metric=metric,
                        recommendation=recommendation, factor=results_utils.ACCEPTABLE_FACTOR)
    # Legend below the x-axis (replaces the one on the right)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3,
              fontsize=20, handlelength=1.5, columnspacing=1.2)   # smaller, so it is no wider than the plot
    subtitle = title(time_category, n_live)   # None for all games
    ax.set_title("MAE in Rating Points per Ply" + (f"\n{subtitle}" if subtitle else ""), pad=20)
    return fig


def fig_recommendation(data, metric="mae", time_category=None):
    """Lines: when is the live estimate good enough? Error per ply, 1.10 x final error, recommended ply (2a, 2b)."""
    if metric != "mae":
        print("  recommendation: the rule was fixed for the MAE, so this figure always uses the MAE")
    test_games = data["test_games"]
    results = {name: results_utils.recommended_ply(data[name], test_games) for name in ["twist_2a", "twist_2b"]}
    for name, (ply, curve) in results.items():
        at = curve.loc[curve["ply"] == ply].iloc[0] if ply else None
        print(f"  {name}: from ply {ply}" + (f", MAE {at['error']:.1f}, threshold {at['threshold']:.1f}" if ply else ""))

    fig, ax = plt.subplots(figsize=(14, 6.5))
    plots.plot_recommendation(ax, results, MODELS_CFG, max_ply=60, factor=results_utils.ACCEPTABLE_FACTOR)
    ax.set_title(title(time_category, len(test_games)))
    return fig


FIGURES = {
    "bars": fig_bars,
    "per_ply": fig_per_ply,
    "live_llm": fig_live_llm,
    "recommendation": fig_recommendation,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show the figures and stop")
    parser.add_argument("--only", choices=FIGURES, help="make only this figure")
    parser.add_argument("--metric", choices=results_utils.METRICS, default="mae", help="error measure (default: mae)")
    parser.add_argument("--time-control", choices=TIME_CATEGORIES, help="only games of this time control (default: all)")
    parser.add_argument("--format", choices=["png", "jpg", "pdf"], default="png", help="file format (default: png)")
    parser.add_argument("--dpi", type=int, default=300, help="resolution of png / jpg (default: 300, print quality)")
    args = parser.parse_args()

    if args.list:
        for name, func in FIGURES.items():
            print(f"{name:<14} {func.__doc__.splitlines()[0]}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = results_utils.load_predictions(FINAL_DIR)                 # load once, used by every figure
    data = results_utils.select_games(data, args.time_control)       # all games if no time control is given
    suffix = f"_{args.metric}" + (f"_{args.time_control}" if args.time_control else "")

    for name in [args.only] if args.only else FIGURES:
        with plt.rc_context(plots.POSTER_STYLE):
            fig = FIGURES[name](data, metric=args.metric, time_category=args.time_control)
            path = OUT_DIR / f"{name}{suffix}.{args.format}"
            fig.savefig(path, bbox_inches="tight", dpi=args.dpi, facecolor="white")   # white, not transparent
            plt.close(fig)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
