"""Make the poster figures from the saved results, in poster style, as PDF.

    conda activate rating_env
    python scripts/make_poster_figures.py --list            # show the figures
    python scripts/make_poster_figures.py --only mae_bars   # one figure
    python scripts/make_poster_figures.py                   # all figures

Input (in git): results/final/, results/llm_v1/. No model is run; takes seconds.
Output: results/poster/<name>.pdf (vector: stays sharp at any size on the poster).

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

FINAL_DIR = REPO_ROOT / "results" / "final"
LLM_DIR = REPO_ROOT / "results" / "llm_v1"
OUT_DIR = REPO_ROOT / "results" / "poster"

MODELS_CFG = plots.MODELS   # the same labels and colors as in the final notebook


def fig_mae_bars(data):
    """Bars: MAE at the last ply of all models (paper and replication: 120,000 test games; LLM: 10,000)."""
    test_games = data["test_games"]
    mae = {"original": results_utils.paper_mae()["original"],
           "replication_clock": results_utils.mae_last_ply(data["replication_clock"], test_games)}
    for name in ["twist_2a", "twist_2b"]:
        mae[name] = results_utils.mae_last_ply(results_utils.last_ply(data[name], test_games), test_games)

    answers = results_utils.load_llm_answers(LLM_DIR)
    true = test_games.set_index("game_id")[["white_true", "black_true"]]
    for variant, rows in answers.groupby("variant"):
        errors = rows[["white", "black"]].to_numpy() - true.loc[rows["game_id"]].to_numpy()
        mae[variant] = float(np.abs(errors).mean())

    baseline = np.full((len(test_games), 2), results_utils.train_mean())
    mae["baseline"] = results_utils.mae_last_ply(baseline, test_games)

    fig, ax = plt.subplots(figsize=(13, 6))
    plots.plot_mae_bars(ax, mae, MODELS_CFG,
                        order=["original", "replication_clock", "twist_2a", "twist_2b", "text_few", "text_zero", "baseline"])
    ax.tick_params(axis="x", labelrotation=20)
    return fig


def fig_mae_per_ply(data):
    """Lines: MAE per ply of 2a and 2b, with the replication and the baseline as reference (120,000 test games)."""
    test_games = data["test_games"]
    curves = {name: results_utils.mae_per_ply(data[name], test_games) for name in ["twist_2a", "twist_2b"]}
    baseline = np.full((len(test_games), 2), results_utils.train_mean())
    reference = {"replication_clock": results_utils.mae_last_ply(data["replication_clock"], test_games),
                 "baseline": results_utils.mae_last_ply(baseline, test_games)}

    fig, ax = plt.subplots(figsize=(12, 6))
    plots.plot_mae_per_ply(ax, curves, MODELS_CFG, max_ply=100, reference=reference)
    return fig


def fig_live_llm(data):
    """Lines: live MAE of the LLM vs. 2a at the cut-off plies (1,000 games; only games that reach the ply)."""
    test_games = data["test_games"]
    answers = results_utils.load_llm_answers(LLM_DIR, live=True)
    row = pd.Series(np.arange(len(test_games)), index=test_games["game_id"])   # game_id -> row in the npz
    rows, plies = row.loc[answers["game_id"]].to_numpy(), answers["max_plies"].to_numpy()
    true = results_utils.true_ratings(test_games)[rows]

    # error per (game, ply): White and Black averaged; 2a on the same (game, ply) pairs as the LLM
    answers["error"] = np.abs(answers[["white", "black"]].to_numpy() - true).mean(axis=1)
    pred_2a = data["twist_2a"][rows, plies - 1]
    answers["error_2a"] = np.abs(pred_2a - true).mean(axis=1)

    llm = answers.groupby(["variant", "max_plies"])["error"].mean().reset_index(name="mae")
    llm = llm.rename(columns={"variant": "model"})
    twist = (answers[answers["variant"] == "text_few"].groupby("max_plies")["error_2a"].mean()
             .reset_index(name="mae").assign(model="twist_2a"))
    live_mae = pd.concat([twist, llm[llm["model"] == "text_few"], llm[llm["model"] == "text_zero"]])

    fig, ax = plt.subplots(figsize=(12, 6))
    plots.plot_live_llm(ax, live_mae, MODELS_CFG)
    ax.axhline(results_utils.mae_last_ply(np.full((len(true), 2), results_utils.train_mean()), test_games.iloc[rows]),
               color=MODELS_CFG["baseline"]["color"], linestyle="--", linewidth=1.5, label=MODELS_CFG["baseline"]["label"])
    ax.legend(frameon=False)
    return fig


FIGURES = {
    "mae_bars": fig_mae_bars,
    "mae_per_ply": fig_mae_per_ply,
    "live_llm": fig_live_llm,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show the figures and stop")
    parser.add_argument("--only", choices=FIGURES, help="make only this figure")
    args = parser.parse_args()

    if args.list:
        for name, func in FIGURES.items():
            print(f"{name:<14} {func.__doc__.splitlines()[0]}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = results_utils.load_predictions(FINAL_DIR)   # load once, used by every figure

    for name in [args.only] if args.only else FIGURES:
        with plt.rc_context(plots.POSTER_STYLE):
            fig = FIGURES[name](data)
            fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
            plt.close(fig)
        print(f"saved {OUT_DIR / f'{name}.pdf'}")


if __name__ == "__main__":
    main()
