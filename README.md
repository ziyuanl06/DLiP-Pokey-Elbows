# Live Chess Ratings: Estimating Players' Skill Levels Move by Move

**Team:** Leo Liu, David Cleve

## Goal

We replicate and extend **Omori & Tadepalli (2025), _Chess Rating Estimation from Moves and Clock Times Using a CNN-LSTM_** ([arXiv:2409.11506](https://arxiv.org/abs/2409.11506), [DOI](https://doi.org/10.1007/978-3-031-86585-5_1)). The model predicts the skill level of both players in a chess game from their moves and clock times. Players' skill levels are represented in rating points typically ranging from 500 to 3000, with no strict bounds. Like the paper, we use data from Lichess, a large open source chess server. Lichess computes players' rating points with the Glicko-2 system and stores them in the data files under the tags `WhiteElo` and `BlackElo`. Although the tags contain the term Elo, a popular chess rating system, the rating points are not on the same scale as Elo ratings.

## Poster

Link to poster in PowerPoint: [Pokey Elbows Poster.pptx](https://amsuni-my.sharepoint.com/:p:/r/personal/david_cleve_student_uva_nl/Documents/Pokey%20Elbows%20Poster.pptx?d=w6f343fc0d0f949e880270b0fcf1f916e&csf=1&web=1&e=ZjbZmb).

## Final notebook

You can find the final notebook under [`notebooks/final_notebook.ipynb`](notebooks/final_notebook.ipynb).

## Omori & Tadepalli's original task and model

- **Input:** the board position after each move, stored as a `T × 12 × 8 × 8` one-hot tensor (moves × piece types × rows × columns), plus the time left on each player's clock after the move.
- **Output:** a rating estimate for White and Black after every move.
- **Architecture:** a CNN learns positional features. These are combined with the clock times and fed into a bidirectional LSTM, which ends in a linear output layer.
- **Training:** batch size 32, learning rate 1e-4, weight decay 1e-5, 50 epochs, dropout 0.5, learning-rate patience 10, learning-rate factor 0.5.
- **Metrics:** mean absolute error (MAE) and mean squared error (MSE), reported per model (with or without clock times) and per time control. The paper reports an average MAE of 182 rating points.

## Data

The games come from the [Lichess database](https://database.lichess.org/). The paper used 1.2 million games from April 2021 to July 2024, 30,000 per month. One month of data is about 30 GB, so we use **600,000 games each from September and October 2026, 1.2 million games in total**. We keep only games that include engine evaluations and clock times.

| | White rating | Black rating | Moves per game |
|---|---:|---:|---:|
| Mean | 1604.6 | 1605.5 | 66.2 |
| Std | 423 | 423 | 28 |
| Range | 400–3362 | 400–3452 | 5–599 |

The original code stores each game as its own pickle file, about 253 GB in total. We convert them to a compact NumPy format of about 5–6 GB that reproduces the same input tensors exactly, so the whole dataset fits in memory. We split the data by game: 10% for testing, and 20% of the remaining games for validation.

## What we did

1. **Replication** ([`1_replication.ipynb`](notebooks/1_replication.ipynb)): we translated the authors' PyTorch model to Keras and trained it from scratch on our data, with and without clock times.
2. **Twist** ([`2_twist.ipynb`](notebooks/2_twist.ipynb)): a **live** rating estimate. The original model sees the whole game, including the moves still to come (bidirectional LSTM), before it guesses the ratings, so it only works once the game is over. Our twist model **only sees the moves played so far** (unidirectional LSTM) and gives a new estimate after every move, as a viewer would. It is trained on the average error over all moves, so that its early estimates are good too, not only the final one. We built two versions: **2a** with a unidirectional LSTM, and **2b** with a causal Transformer in place of the LSTM, which also sees only the past moves.
3. **LLM comparison** ([`3_llm_comparison.ipynb`](notebooks/3_llm_comparison.ipynb)): can GPT-6 Luna estimate the ratings as well as our models? We gave OpenAI's GPT-6 Luna the game moves and clock times and asked for both ratings. We used two variants: **zero-shot** (only the test game) and **few-shot** (three games as an example, then the test game). We tuned the prompt on 100 validation games. Then we ran it on 10,000 test games at the **last ply**, and on 1,000 of these games **live**, after plies 1, 5, 10, …, 40.

## Results of replication and twist

Test set: 120,000 games. Loss: MAE in rating points, lower is better. Mean baseline (predicting the average rating for everyone): 344.

| Model | Test MAE | Notes |
|---|---:|---|
| Paper (RatingNet, with clock) | 182 | their data, 2021–2024 |
| Our **replication** in Keras, bidirectional LSTM, with clock | **209** | stopped early after 43 epochs |
| Our replication, without clock | 234 | stopped early after 36 epochs |
| Our **twist 2a:** unidirectional LSTM, with clock (at the last move) | **204** | stopped early after 57 epochs |
| Our twist 2a (averaged over all moves) | 221 | |
| Our twist 2b: causal Transformer, with clock (at the last move) | 209 | stopped early after 48 epochs |
| Our twist 2b (averaged over all moves) | 227 | |

- **Replication vs. the paper.** Our loss is higher than the paper's in every time control, by 17 (classical) to 36 rating points (bullet).
- **The twist works as well as the replication.** Seeing only the past moves and training on the average error over all moves costs nothing: at the end of the game, the twist model is even **slightly better** than the bidirectional replication (4.5 rating points, 95% interval 3.8–5.2), and at least as good in every time control.
- **Good estimates early in the game.** The twist's loss falls quickly with the moves seen and is within 10% of its final loss from **ply 18** (move 9) on. The bidirectional replication, given the same partial games, needs ply 27.
- **The Transformer is worse than the LSTM.** The Transformer is 4.2 rating points worse than the unidirectional LSTM at the last move (95% interval 3.6–4.9) and 5.1 rating points worse averaged over all moves. At the last move it is level with the replication (difference −0.3, 95% interval −1.0 to 0.4).

## Results of LLM comparison

We used the same 10,000 test games for every model. Loss: MAE in rating points, 95% bootstrap interval. Bias: mean of estimate minus true rating. r: correlation with the true rating. We ordered the models in the table from best to worst MAE.

| Model | MAE | 95% interval | Bias | r |
|---|---:|---:|---:|---:|
| Twist 2a (LSTM) | **204.8** | 201.7–208.1 | +16 | 0.80 |
| Replication, with clock | 208.8 | 205.7–211.9 | −8 | 0.79 |
| Replication, without clock | 235.5 | 232.1–239.1 | −12 | 0.71 |
| LLM, few-shot | 336.6 | 331.8–341.5 | −140 | 0.41 |
| Mean baseline | 344.2 | 339.2–349.0 | −1 | – |
| LLM, zero-shot | 373.4 | 368.0–378.6 | −229 | 0.38 |

- **Our models are better**. They beat the LLM by 128–169 rating points (paired t-tests, all p < 0.001, d = 0.5–0.6).
- **The LLM is barely better than guessing the average rating.** Few-shot beats the mean baseline by 8 rating points in MAE. Zero-shot is worse than the baseline. 
- **The LLM underestimates the players.** The bias is −229 rating points for zero-shot and −140 rating points for few-shot. Giving examples in advance helps: few-shot is 37 rating points better than zero-shot (95% interval 34–40).
- **The LLM is worst in fast games.** In bullet its MAE is 426 (few-shot) and 492 (zero-shot), against a baseline of 366. In ultrabullet it is 442 and 662. It beats the baseline only in blitz and rapid.
- **The LLM does not improve as the game goes on.** From ply 1 to ply 40 the error of our unidirectional LSTM falls from 327 to 206 rating points. The LLM's slightly increases over time: 330–343 for few-shot, 356–382 for zero-shot.

## Implications

- **Live tracking of games is possible.** Our twist, run move by move, can show both players' estimated ratings during the game, e.g. for viewers of a live broadcast or for spotting a mismatched pairing of players. After about 9 moves the estimate is close to what the twist knows at the end of the game.
- **The estimates are a little rough.** An error of about 200 rating points is useful for telling a beginner from an intermediate or master, not for fine distinctions.
- **Specialized training matters; a general LLM is no substitute.** Even with examples, GPT-6 Luna is hardly better than guessing the average rating, and more moves do not help it. Our models were trained on 864,000 games and do far better. They are also far cheaper: one forward pass per move, against about 1,300 input and 1,300 output tokens per LLM call.

## Repository layout

| Path | Contents |
|---|---|
| `ratingnet/` | The authors' original PyTorch code, unmodified |
| `notebooks/0_preprocessing.ipynb` | Data pipeline: pilot and full run, descriptive statistics, compact format, train/val/test split |
| `notebooks/1_replication.ipynb` | Replication: input pipeline, model, checks, training, test, comparison with the paper |
| `notebooks/2_twist.ipynb` | Twist: live models 2a (LSTM) and 2b (Transformer), training, error per move, t-tests, recommended move |
| `notebooks/3_llm_comparison.ipynb` | LLM comparison: prompts, pilot, full run, comparison with our models, t-tests |
| `notebooks/final_notebook.ipynb` | Final report |
| `notebooks/config/` | Saved configurations of all runs |
| `src/` | Data loading, models and training: `*_rep.py` (replication), `*_twist.py` (twist), `compact_data.py`, `run_utils.py`, `llm_compare.py` (games as PGN, prompts and API calls for the LLM) |
| `scripts/` | Compact dataset (convert, merge, verify); GPU runs (`setup_gpu.sh`, `gpu_check.py`, `gpu_bench.py`, `sync_runs.sh`, `run_status.sh`) |
| `results/` | Metrics, training histories, t-tests and figures of the replication and the twist models (`twist_transformer_v1/` for 2b); LLM answers, prompts and figures in `llm_v1/` |
| `chat history/` | Exported AI-assistant conversations |

## Setup

```bash
conda env create -f environment.yml
conda activate rating_env
```

Download the monthly `.pgn.zst` files from Lichess and set the paths and months in the configuration cell of [`notebooks/0_preprocessing.ipynb`](notebooks/0_preprocessing.ipynb).

The full training runs use a rented GPU and a config saved by the notebooks:

```bash
python src/train_rep.py   --config notebooks/config/replication_replication_v1.json [--no-clock]
python src/train_twist.py --config notebooks/config/twist_twist_lstm_v1.json
python src/train_twist.py --config notebooks/config/twist_twist_transformer_v1.json
```

The LLM comparison reads the OpenAI API key from the environment variable `OPENAI_API_KEY`.