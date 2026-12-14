"""Make the small files that notebooks/final_notebook.ipynb reads, so it runs from a fresh clone.

    conda activate rating_env
    python scripts/make_final_data.py --list             # show the steps
    python scripts/make_final_data.py --only test_games  # one step
    python scripts/make_final_data.py                    # all steps, in order

Input (only on the Mac Studio, only read, never changed):
    /Users/Shared/DLiP/runs                 final models and test predictions
    /Users/Shared/DLiP/data                 compact dataset and descriptives
Output (in git), results/final/:
    test_games.parquet                      one row per test game; its row order is used by the pred_*.npz files
    pred_twist_2a.npz, pred_twist_2b.npz    predictions after every ply, 120,000 games
    pred_replication.parquet                predictions at the last ply, with and without clock
    pred_replication_per_ply.parquet        predictions after every ply, 20,000 games
    descriptives_games.parquet              ratings, time control and length of all 1.2 million games
    checkpoints/<model>/                    best.keras and config.json of the four final models
    sample_games/                           a few random test games in the compact format
    manifest.json                           sizes, checksums and number of games

Not called models/ or data/: .gitignore skips folders with those names.
Results come from the full test set. sample_games/ only shows how the input and the models work.
"""
import argparse
import datetime
import hashlib
import json
import shutil
import sys
import numpy as np
import pandas as pd
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from compact_data import game_slice, load_compact  # noqa: E402

RUNS_DIR = Path("/Users/Shared/DLiP/runs")
DATA_DIR = Path("/Users/Shared/DLiP/data")
COMPACT_DIR = DATA_DIR / "compact_games"
OUT_DIR = REPO_ROOT / "results" / "final"

# The final run of each model (name in results/final/: run folder)
RUNS = {
    "replication_clock": "replication_v1_clock_2026-12-06_19-08-35",
    "replication_noclock": "replication_v1_noclock_2026-12-06_19-08-38",
    "twist_2a": "twist_lstm_v1_2026-12-08_23-09-17",
    "twist_2b": "twist_transformer_v1_2026-12-11_11-17-42",
}
REPLICATION_TEST_DIR = RUNS_DIR / "replication_v1_test"

N_GAMES = 1_200_000
N_TEST = 120_000
MAX_MOVES = 100              # plies seen by the models
SAMPLE_SIZE = 1_000          # games in sample_games/
SAMPLE_SEED = 2303
MAX_FILE_MB = 100            # GitHub refuses larger files

# MAE (Elo) from the notebooks, to check that the small files give the same results
EXPECTED_MAE_LAST = {"replication_clock": 208.81, "replication_noclock": 233.81,
                     "twist_2a": 204.31, "twist_2b": 208.55}
EXPECTED_MAE_ALL_PLIES = {"twist_2a": 221.48, "twist_2b": 226.61}
TOLERANCE = 0.01

# Number of parameters, to check that the right models were copied
EXPECTED_PARAMS = {"replication_clock": 759_618, "replication_noclock": 759_618,
                   "twist_2a": 543_554, "twist_2b": 568_066}

# Files that write_manifest expects in OUT_DIR
EXPECTED_FILES = ["test_games.parquet", "pred_twist_2a.npz", "pred_twist_2b.npz", "pred_replication.parquet",
                  "pred_replication_per_ply.parquet", "descriptives_games.parquet",
                  *[f"checkpoints/{name}/{file}" for name in RUNS for file in ("best.keras", "config.json")],
                  *[f"sample_games/{file}" for file in ("boards.npy", "clocks.npy", "evals.npy", "offsets.npy",
                                                        "games.parquet", "manifest.json")]]


def make_test_games():
    """One table with everything about the test games that is not a prediction.

    Columns: game_id, white_true, black_true, time_category, n_plies, length (= min(n_plies, MAX_MOVES)).
    """
    # TODO 1: load game_ids, true and lengths from the 2a test_predictions.npz (RUNS["twist_2a"]).
    #         Keep this row order: make_twist_predictions relies on it.
    # TODO 2: time_category and n_plies come from REPLICATION_TEST_DIR / "test_predictions.parquet".
    #         That file has two rows per game (with and without clock): take one, then match on game_id.
    # TODO 3: checks: N_TEST rows, no game twice, no missing values, length == min(n_plies, MAX_MOVES),
    #         true ratings equal in both files (np.allclose, atol=0.01: they are float32).
    # TODO 4: save as OUT_DIR / "test_games.parquet" (index=False).
    
    test_pred_path = RUNS_DIR / RUNS["twist_2a"] / "test_predictions.npz"
    with np.load(test_pred_path) as saved:
        game_ids = saved["game_ids"]   # (120000,)
        true = saved["true"]           # (120000, 2): White, Black
        lengths = saved["lengths"]     # (120000,): plies the model saw, at most 100

    time_cat_path = REPLICATION_TEST_DIR / "test_predictions.parquet"

    time_cat = pd.read_parquet(Path(time_cat_path))
    info = time_cat.loc[time_cat["clock"], ["game_id", "time_category", "n_plies"]]
    games = pd.DataFrame({
        "game_id": game_ids,
        "white_true": true[:, 0],
        "black_true": true[:, 1],
        "length": lengths,
    })

    games = games.merge(info, on="game_id", how="left", validate="one_to_one")

    assert len(games) == N_TEST
    assert np.array_equal(games["game_id"], game_ids)     # order unchanged
    assert games.notna().all().all()                      # every game was found
    assert (games["length"] == games["n_plies"].clip(upper=MAX_MOVES)).all()

    games.to_parquet(OUT_DIR / "test_games.parquet", index=False)


def make_twist_predictions():
    """Predictions of 2a and 2b after every ply, rounded to whole rating points (int16).

    Same row order as test_games.parquet. Plies after the end of a game are 0: that is not a prediction,
    so mask them with `length`.
    """
    test_games = pd.read_parquet(OUT_DIR / "test_games.parquet")
    true = test_games[["white_true", "black_true"]].to_numpy()     # (120000, 2)

    for name in ["twist_2a", "twist_2b"]:
        # Load the predictions of the final run
        test_pred_path = RUNS_DIR / RUNS[name] / "test_predictions.npz"
        with np.load(test_pred_path) as saved:
            pred = saved["pred"]           # (120000, 100, 2): after every ply, White and Black
            game_ids = saved["game_ids"]   # (120000,)
            lengths = saved["lengths"]     # (120000,): plies the model saw, at most 100

        # Same row order as test_games.parquet
        if not np.array_equal(game_ids, test_games["game_id"]):
            rows = pd.Index(game_ids).get_indexer(test_games["game_id"])
            assert (rows >= 0).all(), f"{name}: some test games have no prediction"
            pred, game_ids, lengths = pred[rows], game_ids[rows], lengths[rows]
        assert np.array_equal(game_ids, test_games["game_id"])
        assert np.array_equal(lengths, test_games["length"])

        # Round, set the plies after the end of the game to 0, and save
        mask = np.arange(MAX_MOVES)[None, :] < lengths[:, None]    # (120000, 100), True = real ply
        pred_small = np.rint(pred)
        pred_small[~mask] = 0
        out_path = OUT_DIR / f"pred_{name}.npz"
        np.savez_compressed(out_path, pred=pred_small.astype("int16"))

        # Check the saved file: same MAE as in the notebooks
        with np.load(out_path) as saved:
            pred_saved = saved["pred"]
        abs_err = np.abs(pred_saved - true[:, None, :]).mean(axis=2, dtype="float64")   # (120000, 100)
        mae_all_plies = abs_err[mask].mean()                                            # real plies only
        mae_last = abs_err[np.arange(len(lengths)), lengths - 1].mean()                 # last ply of each game
        print(f"{name}: MAE last ply {mae_last:.2f}, all plies {mae_all_plies:.2f}; "
              f"{out_path.stat().st_size / 1e6:.1f} MB")
        assert abs(mae_last - EXPECTED_MAE_LAST[name]) < TOLERANCE, f"{name}: wrong MAE at the last ply"
        assert abs(mae_all_plies - EXPECTED_MAE_ALL_PLIES[name]) < TOLERANCE, f"{name}: wrong MAE over all plies"


def make_replication_predictions():
    """Predictions of the replication: at the last ply (all test games) and after every ply (20,000 games)."""
    # TODO 1: last ply: REPLICATION_TEST_DIR / "test_predictions.parquet" (5 MB). Keep only game_id, clock,
    #         white_pred, black_pred; the rest is in test_games.parquet.
    #         Check N_TEST games for each value of clock, and the MAE against EXPECTED_MAE_LAST.
    #         Save as pred_replication.parquet.
    # TODO 2: every ply: "per_move_predictions.parquet" (33 MB). Keep game_id, ply, clock, white_pred,
    #         black_pred and move_loss (for the blunder analysis in 3.3). Use small types, e.g. int8 for
    #         ply (at most 100), int16 for the rounded predictions, float32 for move_loss.
    #         Check that all 20,000 games are in test_games.parquet.
    #         Save as pred_replication_per_ply.parquet.
    test_games = pd.read_parquet(OUT_DIR / "test_games.parquet")

     # Last ply: one file for both models (with and without clock)
    replication = pd.read_parquet(REPLICATION_TEST_DIR / "test_predictions.parquet")
    replication = replication[["game_id", "clock", "white_pred", "black_pred"]]
    out_path = OUT_DIR / "pred_replication.parquet"
    replication.to_parquet(out_path, index=False)

     # Check the saved file: same MAE as in the notebooks
    saved = pd.read_parquet(out_path)
    for name, clock in [("replication_clock", True), ("replication_noclock", False)]:
        part = saved[saved["clock"] == clock]
        assert len(part) == N_TEST
        part = test_games.merge(part, on="game_id", how="left", validate="one_to_one")
        assert part.notna().all().all()                  # every test game was found

        pred = part[["white_pred", "black_pred"]].to_numpy()
        true = part[["white_true", "black_true"]].to_numpy()
        mae = np.abs(pred - true).mean(dtype="float64")
        print(f"{name}: MAE last ply {mae:.2f}")
        assert abs(mae - EXPECTED_MAE_LAST[name]) < TOLERANCE, f"{name}: wrong MAE"

    # Every ply: 20,000 games, one row per game, clock setting and ply
    per_ply = pd.read_parquet(REPLICATION_TEST_DIR / "per_move_predictions.parquet")
    per_ply = per_ply[["game_id", "ply", "clock", "white_pred", "black_pred", "move_loss"]]
    per_ply = per_ply.round({"white_pred": 0, "black_pred": 0})      # whole rating points
    per_ply = per_ply.astype({"game_id": "int32", "ply": "int8", "white_pred": "int16",
                              "black_pred": "int16", "move_loss": "float32"})
    out_path = OUT_DIR / "pred_replication_per_ply.parquet"
    per_ply.to_parquet(out_path, index=False)

    # Check the saved file
    saved = pd.read_parquet(out_path)
    assert saved["game_id"].isin(test_games["game_id"]).all()
    assert (saved.groupby("clock")["game_id"].nunique() == 20_000).all()
    assert not saved.duplicated(["game_id", "clock", "ply"]).any()

    # The estimate after a game's last ply must be the full-game estimate of TODO 1
    last = saved.merge(test_games[["game_id", "length"]], on="game_id")
    last = last[last["ply"] == last["length"]]
    last = last.merge(replication, on=["game_id", "clock"], suffixes=("", "_full"), validate="one_to_one")
    assert len(last) == 2 * 20_000
    diff = np.abs(last[["white_pred", "black_pred"]].to_numpy()
                  - last[["white_pred_full", "black_pred_full"]].to_numpy())
    print(f"per ply: {out_path.stat().st_size / 1e6:.1f} MB, largest difference at the last ply {diff.max():.2f}")
    assert diff.max() < 0.51, "per-ply and full-game predictions do not match"

        



def copy_descriptives():
    """Ratings, time control and length of all 1.2 million games (Table 1), without boards and moves."""
    source = DATA_DIR / "descriptives" / "descriptives_games.parquet"
    games = pd.read_parquet(source)
    assert len(games) == N_GAMES
    assert games.notna().all().all()

    # Same mean and standard deviation as in the README
    ratings = games[["white_elo", "black_elo"]].to_numpy()         # (1200000, 2)
    print(f"ratings: mean {ratings.mean():.1f}, SD {ratings.std():.1f}; mean length {games['n_moves'].mean():.1f} plies")
    assert abs(ratings.mean() - 1605.0) < 0.1
    assert abs(ratings.std() - 423.0) < 0.1

    shutil.copy(source, OUT_DIR / source.name)


def copy_checkpoints():
    """best.keras and config.json of the four final models, for the check in Section 2.3."""
    # Imported here, because TensorFlow is slow to load and only this step needs it.
    # model_rep and model_twist look unused, but load_model needs them: they define our own layers.
    import keras
    import model_rep    # noqa: F401
    import model_twist  # noqa: F401

    for name, run in RUNS.items():
        folder = OUT_DIR / "checkpoints" / name
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(RUNS_DIR / run / "checkpoints" / "best.keras", folder)    # not last.keras: best.keras was tested
        shutil.copy(RUNS_DIR / run / "config.json", folder)

        # Check that the copy loads and is the right model
        model = keras.models.load_model(folder / "best.keras", compile=False)
        size = (folder / "best.keras").stat().st_size / 1e6
        print(f"{name}: {model.count_params():,} parameters, {size:.1f} MB")
        assert model.count_params() == EXPECTED_PARAMS[name], f"{name}: wrong number of parameters"


def make_sample_games():
    """SAMPLE_SIZE random test games in the compact format, so compact_data.load_compact can read them.

    game_id is 0 ... SAMPLE_SIZE - 1 here, because game_slice uses it as the row number.
    original_game_id is the game_id in test_games.parquet and in the saved predictions.
    """
    # Draw the games purely at random
    test_games = pd.read_parquet(OUT_DIR / "test_games.parquet")
    rng = np.random.default_rng(SAMPLE_SEED)
    sample_ids = np.sort(rng.choice(test_games["game_id"].to_numpy(), size=SAMPLE_SIZE, replace=False))

    # Cut their plies out of the full dataset
    data = load_compact(COMPACT_DIR, mmap=True)                    # mmap: reads only the plies we need
    slices = [game_slice(data, game_id) for game_id in sample_ids]
    folder = OUT_DIR / "sample_games"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ["boards", "clocks", "evals"]:
        np.save(folder / f"{name}.npy", np.concatenate([data[name][plies] for plies in slices]))

    # Game i of the sample = rows offsets[i]:offsets[i + 1]
    n_plies = [plies.stop - plies.start for plies in slices]
    offsets = np.concatenate([[0], np.cumsum(n_plies)]).astype("int64")
    np.save(folder / "offsets.npy", offsets)

    # One row per game, with new game IDs
    games = data["games"].iloc[sample_ids].drop(columns=["White", "Black", "file"])
    games = games.rename(columns={"game_id": "original_game_id"}).reset_index(drop=True)
    games.insert(0, "game_id", np.arange(SAMPLE_SIZE))
    games.to_parquet(folder / "games.parquet", index=False)

    manifest = {"source": "random sample of the test games", "seed": SAMPLE_SEED,
                "n_games": SAMPLE_SIZE, "n_plies": int(offsets[-1])}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Check the saved sample: every game is the same as in the full dataset
    sample = load_compact(folder)
    assert np.array_equal(sample["games"]["original_game_id"], sample_ids)
    for game_id, plies in enumerate(slices):
        for name in ["boards", "clocks", "evals"]:
            assert np.array_equal(sample[name][game_slice(sample, game_id)], data[name][plies], equal_nan=True), \
                f"game {game_id}: different {name}"
    size = sum(file.stat().st_size for file in folder.iterdir()) / 1e6
    print(f"sample: {SAMPLE_SIZE:,} games, {offsets[-1]:,} plies, {size:.1f} MB")


def write_manifest():
    """List every file in OUT_DIR with its size and SHA-256, and stop if one is too large for GitHub."""
    manifest_path = OUT_DIR / "manifest.json"
    paths = [path for path in sorted(OUT_DIR.rglob("*"))
             if path.is_file() and path != manifest_path and path.name != ".DS_Store"]

    # Every step must have run
    names = [path.relative_to(OUT_DIR).as_posix() for path in paths]
    missing = [name for name in EXPECTED_FILES if name not in names]
    assert not missing, f"run the other steps first, missing: {missing}"

    files = {}
    for name, path in zip(names, paths):
        size_mb = path.stat().st_size / 1e6
        assert size_mb < MAX_FILE_MB, f"{name} is too large for GitHub: {size_mb:.0f} MB"
        files[name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f"{size_mb:7.2f} MB  {name}")
    print(f"{sum(file['bytes'] for file in files.values()) / 1e6:7.2f} MB  in total, {len(files)} files")

    manifest = {"created": datetime.date.today().isoformat(), "script": "scripts/make_final_data.py", "runs": RUNS,
                "sample_size": SAMPLE_SIZE, "sample_seed": SAMPLE_SEED, "files": files}
    manifest_path.write_text(json.dumps(manifest, indent=2))


# In this order: the steps after test_games need test_games.parquet, and the manifest lists all files
STEPS = {
    "test_games": make_test_games,
    "twist": make_twist_predictions,
    "replication": make_replication_predictions,
    "descriptives": copy_descriptives,
    "checkpoints": copy_checkpoints,
    "sample": make_sample_games,
    "manifest": write_manifest,
}


def main():
    parser = argparse.ArgumentParser(description="Make the files for final_notebook.ipynb (results/final/).")
    parser.add_argument("--only", choices=STEPS, help="run one step")
    parser.add_argument("--list", action="store_true", help="show the steps and stop")
    args = parser.parse_args()

    if args.list:
        for name, step in STEPS.items():
            print(f"{name:13s} {step.__doc__.splitlines()[0]}")
        return

    for folder in (RUNS_DIR, COMPACT_DIR):
        if not folder.is_dir():
            sys.exit(f"Missing {folder}: this script only runs on the Mac Studio.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name in [args.only] if args.only else STEPS:
        print(f"== {name}")
        try:
            STEPS[name]()
        except NotImplementedError:
            sys.exit(f"Step '{name}' is still a TODO.")


if __name__ == "__main__":
    main()
