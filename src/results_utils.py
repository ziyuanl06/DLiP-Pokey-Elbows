"""Load the saved test predictions and compute the errors for the report and the poster.

Used by notebooks/final_notebook.ipynb (Section 3) and scripts/make_poster_figures.py,
so both show the same numbers. Reads only results/final/ and results/llm_v1/; no model is run.

Steps:
    load_predictions     results/final/ -> one dict with all saved predictions
    select_games         keep only the games of one time control (in every array)
    error_last_ply       predictions at the last ply -> MAE or MSE per model (Table 4, bars)
    error_per_ply        predictions after every ply -> MAE or MSE at ply 1 ... 100 (2a, 2b)
    load_llm_answers     answers.jsonl -> one row per game and variant (full games or live)
    bootstrap_ci         errors per game -> 95% interval of their mean (error bars)

metric is "mae" (mean absolute error, rating points) or "mse" (mean squared error, rating points²),
averaged over both players of every game, as in notebooks 1-3.

File formats (made by scripts/make_final_data.py):
    test_games.parquet        game_id, white_true, black_true, length (= min(n_plies, 100)),
                              time_category, n_plies; its row order is the row order of the npz files
    pred_twist_2a/2b.npz      "pred": (120000, 100, 2) int16, (White, Black) after every ply;
                              0 after the end of a game (ply >= length): mask these out
    pred_replication.parquet  game_id, clock (True/False), white_pred, black_pred; last ply only
"""
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_PLIES = 100   # plies seen by the models
N_BOOTSTRAP = 2000   # as in notebooks 2 and 3 (CONFIG["evaluation"])
CI = 95
SEED = 2303
METRICS = {"mae": "MAE (rating points)", "mse": "MSE (rating points²)"}   # metric -> axis label


def error(diff, metric="mae"):
    """Absolute (mae) or squared (mse) error, element by element."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {list(METRICS)}, not {metric!r}")
    return np.abs(diff) if metric == "mae" else diff ** 2


def train_mean():
    """Mean rating of the training games (1604.92): the mean baseline predicts this for every player."""
    with open(REPO_ROOT / "results" / "replication_v1" / "metrics.json") as f:
        return json.load(f)["baseline"]["mean_train"]


def paper_error(time_category=None, metric="mae"):
    """MAE or MSE of the original paper (Omori & Tadepalli), from its tables, for all games or one time control.

    Returns:
        {"original": ..., "original_noclock": ..., "paper_mean": ...}; all games, MAE: 182, 239, 346.
        The paper used other games: only a rough reference, especially per time control.
    """
    error(0.0, metric)   # checks the metric name
    paper = pd.read_csv(REPO_ROOT / "results" / "replication_v1" / f"comparison_paper_{metric}.csv", index_col=0)
    row = paper.loc[time_category or "all"]
    return {"original": float(row["Paper: RatingNet"]),
            "original_noclock": float(row["Paper: no clock"]),
            "paper_mean": float(row["Paper: mean"])}


def true_ratings(test_games):
    """(N, 2) true (White, Black) ratings in the row order of test_games."""
    return test_games[["white_true", "black_true"]].to_numpy(dtype=float)


def last_ply(pred, test_games):
    """(N, 100, 2) predictions after every ply -> (N, 2) after the last real ply (at most ply 100)."""
    return pred[np.arange(len(test_games)), test_games["length"].to_numpy() - 1]


def load_predictions(final_dir):
    """All saved test predictions in one dict.

    Args:
        final_dir: Path to results/final/.

    Returns:
        dict with
            "test_games":          DataFrame, 120,000 rows
            "replication_clock":   (120000, 2) float, last ply, same row order as test_games
            "replication_noclock": (120000, 2) float, last ply
            "twist_2a":            (120000, 100, 2) float, every ply
            "twist_2b":            (120000, 100, 2) float, every ply
    """
    final_dir = Path(final_dir)
    test_games = pd.read_parquet(final_dir / "test_games.parquet")
    data = {"test_games": test_games}

    replication = pd.read_parquet(final_dir / "pred_replication.parquet")
    for clock, name in [(True, "replication_clock"), (False, "replication_noclock")]:
        rows = replication[replication["clock"] == clock].set_index("game_id")
        data[name] = rows.loc[test_games["game_id"], ["white_pred", "black_pred"]].to_numpy(dtype=float)

    for name in ["twist_2a", "twist_2b"]:
        with np.load(final_dir / f"pred_{name}.npz") as f:
            data[name] = f["pred"].astype(float)

    for name, pred in data.items():
        assert len(pred) == len(test_games), f"{name}: {len(pred)} games, expected {len(test_games)}"
    return data


def select_games(data, time_category=None):
    """Keep only the test games of one time control, in every array of data.

    Args:
        data: output of load_predictions.
        time_category: "ultrabullet", "bullet", "blitz", "rapid", "classical", or None (all games).

    Returns:
        dict like data; all arrays keep the row order of data["test_games"].
    """
    if time_category is None:
        return data
    keep = (data["test_games"]["time_category"] == time_category).to_numpy()
    if not keep.any():
        raise ValueError(f"no test games with time_category {time_category!r}")
    selected = {name: values[keep] for name, values in data.items() if name != "test_games"}
    selected["test_games"] = data["test_games"][keep].reset_index(drop=True)
    return selected


def game_errors(pred_last, test_games, metric="mae"):
    """(N,) error of every game at the last ply, White and Black averaged; its mean is error_last_ply."""
    return error(pred_last - true_ratings(test_games), metric).mean(axis=1)


def bootstrap_ci(values, n_bootstrap=N_BOOTSTRAP, ci=CI, seed=SEED):
    """Percentile bootstrap interval of the mean, as in notebooks 2 and 3.

    Args:
        values: (N,) one error per game (White and Black averaged): whole games are drawn
            with replacement, because White and Black of a game belong together.

    Returns:
        (low, high) in the unit of values.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_bootstrap)])
    low, high = np.percentile(means, [(100 - ci) / 2, (100 + ci) / 2])
    return float(low), float(high)


def error_last_ply(pred_last, test_games, metric="mae"):
    """MAE or MSE at the last ply, over both players.

    Args:
        pred_last: (N, 2) predictions at the last ply (White, Black).
        test_games: DataFrame with white_true, black_true, same row order.
        metric: "mae" or "mse".

    Returns:
        float, rating points (mae) or rating points² (mse).

    For 2a / 2b, take the last real ply first: pred[np.arange(N), length - 1].
    Expected values (results/final/manifest checks): replication 208.81, no clock 233.81,
    2a 204.31, 2b 208.55; mean baseline 344.1. MSE: replication 72,153.
    """
    return float(game_errors(pred_last, test_games, metric).mean())


def error_per_ply(pred, test_games, max_ply=100, metric="mae"):
    """MAE or MSE after each ply, over the games that are still running at that ply.

    Args:
        pred: (N, 100, 2) predictions after every ply.
        test_games: DataFrame with white_true, black_true, length.
        max_ply: last ply to return.
        metric: "mae" or "mse".

    Returns:
        DataFrame with columns ply (1 ... max_ply), error, low, high, n_games.
        low / high: 95% interval of the mean per ply, mean ± 1.96 SE (normal approximation:
        a bootstrap over 100 plies x 120,000 games would take minutes; with n >= 800 games per ply
        both give the same interval).
    """
    diff = pred[:, :max_ply] - true_ratings(test_games)[:, None, :]
    errors = error(diff, metric).mean(axis=2)                                                # (N, max_ply), both players
    real = np.arange(max_ply)[None, :] < test_games["length"].to_numpy()[:, None]           # ply t is real if t < length
    n_games = real.sum(axis=0)
    masked = np.where(real, errors, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):   # NaN where no game is left
        mean = np.nanmean(masked, axis=0) if real.any() else np.full(max_ply, np.nan)
        se = np.nanstd(masked, axis=0, ddof=1) / np.sqrt(n_games)
    z = NormalDist().inv_cdf(0.5 + CI / 200)
    return pd.DataFrame({"ply": np.arange(1, max_ply + 1), "error": mean,
                         "low": mean - z * se, "high": mean + z * se, "n_games": n_games})


def load_llm_answers(llm_dir, live=False):
    """LLM answers of the full run (prompt v2) for the full games or the live part.

    Args:
        llm_dir: Path to results/llm_v1/.
        live: False -> the 10,000 test games (test_game_ids.csv, max_plies 100);
              True  -> the 1,000 live games (live_game_ids.csv, several max_plies).

    Returns:
        DataFrame: game_id, variant (text_zero / text_few), max_plies, white, black.
    """
    llm_dir = Path(llm_dir)
    ids_file = "live_game_ids.csv" if live else "test_game_ids.csv"
    game_ids = set(pd.read_csv(llm_dir / ids_file)["game_id"])

    answers = pd.read_json(llm_dir / "answers.jsonl", lines=True)
    answers = answers[(answers["version"] == "v2") & answers["game_id"].isin(game_ids)]
    answers = answers[answers["max_plies"] != MAX_PLIES] if live else answers[answers["max_plies"] == MAX_PLIES]
    answers = answers[["game_id", "variant", "max_plies", "white", "black"]].copy()
    answers[["white", "black"]] = answers[["white", "black"]].astype(float).fillna(train_mean())
    assert not answers.duplicated(["game_id", "variant", "max_plies"]).any(), "an answer is in the file twice"
    return answers.reset_index(drop=True)
