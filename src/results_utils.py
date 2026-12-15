"""Load the saved test predictions and compute the errors for the report and the poster.

Used by notebooks/final_notebook.ipynb (Section 3) and scripts/make_poster_figures.py,
so both show the same numbers. Reads only results/final/ and results/llm_v1/; no model is run.

Steps:
    load_predictions     results/final/ -> one dict with all saved predictions
    mae_last_ply         predictions at the last ply -> MAE per model (Table 4, bars)
    mae_per_ply          predictions after every ply -> MAE at ply 1 ... 100 (2a, 2b)
    load_llm_answers     answers.jsonl -> one row per game and variant (full games or live)

File formats (made by scripts/make_final_data.py):
    test_games.parquet        game_id, white_true, black_true, length (= min(n_plies, 100)),
                              time_category, n_plies; its row order is the row order of the npz files
    pred_twist_2a/2b.npz      "pred": (120000, 100, 2) int16, (White, Black) after every ply;
                              0 after the end of a game (ply >= length): mask these out
    pred_replication.parquet  game_id, clock (True/False), white_pred, black_pred; last ply only
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_PLIES = 100   # plies seen by the models


def train_mean():
    """Mean rating of the training games (1604.92): the mean baseline predicts this for every player."""
    with open(REPO_ROOT / "results" / "replication_v1" / "metrics.json") as f:
        return json.load(f)["baseline"]["mean_train"]


def paper_mae():
    """MAE of the original paper (Omori & Tadepalli), from its tables: {"original": 182, "original_noclock": 239, "paper_mean": 346}."""
    paper = pd.read_csv(REPO_ROOT / "results" / "replication_v1" / "comparison_paper_mae.csv", index_col=0)
    return {"original": float(paper.loc["all", "Paper: RatingNet"]),
            "original_noclock": float(paper.loc["all", "Paper: no clock"]),
            "paper_mean": float(paper.loc["all", "Paper: mean"])}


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


def mae_last_ply(pred_last, test_games):
    """MAE at the last ply, over both players.

    Args:
        pred_last: (N, 2) predictions at the last ply (White, Black).
        test_games: DataFrame with white_true, black_true, same row order.

    Returns:
        float, rating points.

    For 2a / 2b, take the last real ply first: pred[np.arange(N), length - 1].
    Expected values (results/final/manifest checks): replication 208.81, no clock 233.81,
    2a 204.31, 2b 208.55; mean baseline 344.1.
    """
    return float(np.abs(pred_last - true_ratings(test_games)).mean())


def mae_per_ply(pred, test_games, max_ply=100):
    """MAE after each ply, over the games that are still running at that ply.

    Args:
        pred: (N, 100, 2) predictions after every ply.
        test_games: DataFrame with white_true, black_true, length.
        max_ply: last ply to return.

    Returns:
        DataFrame with columns ply (1 ... max_ply), mae, n_games.
    """
    errors = np.abs(pred[:, :max_ply] - true_ratings(test_games)[:, None, :]).mean(axis=2)   # (N, max_ply), both players
    real = np.arange(max_ply)[None, :] < test_games["length"].to_numpy()[:, None]           # ply t is real if t < length
    n_games = real.sum(axis=0)
    return pd.DataFrame({"ply": np.arange(1, max_ply + 1),
                         "mae": (errors * real).sum(axis=0) / n_games,
                         "n_games": n_games})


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
