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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
import plots           # noqa: E402
import results_utils   # noqa: E402

FINAL_DIR = REPO_ROOT / "results" / "final"
LLM_DIR = REPO_ROOT / "results" / "llm_v1"
OUT_DIR = REPO_ROOT / "results" / "poster"

# TODO: same labels and colors as CONFIG["models"] in the final notebook.
# Better: move CONFIG["models"] to one place (e.g. src/plots.py) and use it in both.
MODELS_CFG = {}


def fig_mae_bars(data):
    """Bars: MAE at the last ply of all models.

    TODO:
        1. MAE per model with results_utils.mae_last_ply; add the paper (182) and the baseline.
        2. fig, ax = plt.subplots(figsize=...)  (poster size, e.g. (10, 6))
        3. plots.plot_mae_bars(ax, mae, MODELS_CFG, order=[...])
        4. return fig
    """
    raise NotImplementedError


def fig_mae_per_ply(data):
    """Lines: MAE per ply of 2a and 2b, with the replication and the baseline as reference.

    TODO: results_utils.mae_per_ply for 2a and 2b -> plots.plot_mae_per_ply -> return fig
    """
    raise NotImplementedError


def fig_live_llm(data):
    """Lines: live MAE of the LLM vs. 2a at the cut-off plies (1,000 games).

    TODO: results_utils.load_llm_answers(LLM_DIR, live=True) + 2a at the same plies
          -> plots.plot_live_llm -> return fig
    """
    raise NotImplementedError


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
