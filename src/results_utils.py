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

    TODO:
        1. Read test_games.parquet.
        2. Read pred_replication.parquet; split by `clock`; put the rows in the order of
           test_games (match on game_id, as in make_final_data.py); keep (white_pred, black_pred).
        3. Read both npz files ("pred") and convert to float.
        4. Check: every array has 120,000 games.
    """
    raise NotImplementedError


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
    TODO
    """
    raise NotImplementedError


def mae_per_ply(pred, test_games, max_ply=100):
    """MAE after each ply, over the games that are still running at that ply.

    Args:
        pred: (N, 100, 2) predictions after every ply.
        test_games: DataFrame with white_true, black_true, length.
        max_ply: last ply to return.

    Returns:
        DataFrame with columns ply (1 ... max_ply), mae, n_games.

    TODO:
        1. Absolute error per ply and player: |pred - true|, true broadcast over the plies.
        2. Mask: ply t is real if t < length (t counted from 0).
        3. Mean over the real plies of each column; n_games = number of real games per ply.
    """
    raise NotImplementedError


def load_llm_answers(llm_dir, live=False):
    """LLM answers of the full run (prompt v2) for the full games or the live part.

    Args:
        llm_dir: Path to results/llm_v1/.
        live: False -> the 10,000 test games (test_game_ids.csv, max_plies 100);
              True  -> the 1,000 live games (live_game_ids.csv, several max_plies).

    Returns:
        DataFrame: game_id, variant (text_zero / text_few), max_plies, white, black.

    TODO:
        1. Read answers.jsonl line by line (json.loads).
        2. Keep version == "v2" and the game IDs of the chosen csv
           (drops the 1,316 pilot answers of v1).
        3. Empty or unreadable answers -> the mean baseline (1604.921), as in 3_llm_comparison.ipynb.
        4. Check the counts against notebook 3 (expected MAE: few-shot 336.6, zero-shot 373.4).
    """
    raise NotImplementedError
