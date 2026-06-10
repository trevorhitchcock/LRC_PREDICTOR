# LRC Win Probability Predictor

This project predicts each player's probability of winning a game of **Left Right Center (LRC)** from a given board state.

The model is trained using Monte Carlo simulations. For each randomly generated board state, thousands of simulated games are played to estimate the true win probability for each player. These simulations are used because of the inherent randomness in Left Right Center. A neural network is then trained to approximate those probabilities quickly.

## Project Goal

Given a board state like:

```python
chips = [8, 2, 0, 1, 4, 0, 3]
current_player = 4
```

the model predicts:

```text
Player 0: 24.37%
Player 1: 13.65%
Player 2: 10.54%
Player 3: 11.01%
Player 4: 10.95%
Player 5: 11.61%
Player 6: 17.87%
```

The model supports games with **4 to 8 players**.

## Rules Assumed

This project assumes standard LRC rules:

* Each player starts with 3 chips.
* On a player's turn, they roll up to 3 dice.
* The number of dice rolled is:

```python
min(3, player_chips)
```

* Each die has six possible faces:

```text
L, R, C, dot, dot, dot
```

* `L`: pass one chip to the player on the left.
* `R`: pass one chip to the player on the right.
* `C`: put one chip in the center.
* `dot`: keep the chip.
* Players with 0 chips skip their turn but can still receive chips later.
* The game ends when only one player has chips remaining.

## Board State Format

A board state is represented by:

```python
chips = [chips_player_0, chips_player_1, ..., chips_player_n]
current_player = player_index
```

Example:

```python
chips = [0, 0, 1, 0, 0, 0, 2]
current_player = 2
```

This means:

* There are 7 players.
* Player 2 has 1 chip.
* Player 6 has 2 chips.
* Everyone else has 0 chips.
* It is currently player 2's turn.

## Model Approach

The model uses a variable-player architecture.

Instead of using one fixed input vector, each player gets their own feature row. For example, a 6-player game produces 6 rows. A 4-player game produces 4 rows.

The same neural network is applied to each player row, producing one score per player. A softmax is then applied across all player scores to get win probabilities.

```text
board state
    ↓
one feature row per player
    ↓
shared neural network
    ↓
one score per player
    ↓
softmax
    ↓
win probability for each player
```

This lets one model handle 4, 5, 6, 7, or 8 players.

## Player Features

Each player row currently has 13 features:

```python
PLAYER_FEATURE_NAMES = [
    "player_chips_divided_by_starting_chips_per_player",
    "player_share_of_remaining_chips",
    "left_neighbor_chips_divided_by_starting_chips_per_player",
    "right_neighbor_chips_divided_by_starting_chips_per_player",
    "is_current_player",
    "turns_until_player_normalized",
    "total_chips_remaining_divided_by_total_starting_chips",
    "max_chips_any_player_divided_by_starting_chips_per_player",
    "num_players_normalized",
    "num_players_with_chips_normalized",
    "is_player_alive",
    "player_has_exactly_one_chip",
    "only_two_players_have_chips",
]
```

These features help the model understand:

* how many chips each player has,
* how close each player is to their next turn,
* who the current player is,
* how many players are still alive,
* how far along the game is,
* neighbor chip counts,
* and special late-game situations.

## Project Structure

```text
LRC_PREDICTOR/
│
├── lrc/
│   ├── __init__.py
│   ├── rules.py
│   ├── simulator.py
│   ├── monte_carlo.py
│   ├── dataset.py
│   ├── features.py
│   └── model.py
│
├── scripts/
│   ├── __init__.py
│   ├── generate_dataset.py
│   ├── train_model.py
│   ├── test_prediction.py
│   ├── evaluate_model.py
│   └── predict_board.py
│
├── notebooks/
│   └── model_analysis.ipynb
│
├── visualizations/
│   └── error_by_players_with_chips.png
│
├── data/
│   ├── X_variable.npy
│   ├── y_variable.npy
│   └── evaluation_results.csv
│
├── models/
│   └── lrc_variable_player_model.pt
│
├── README.md
└── requirements.txt
```

## Install Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

The main required libraries are:

```text
numpy
pandas
matplotlib
torch
jupyter
```

## Quick Start

Generate data:

```bash
python -m scripts.generate_dataset
```

Train the model:

```bash
python -m scripts.train_model
```

Evaluate the model:

```bash
python -m scripts.evaluate_model
```

Predict a custom board:

```bash
python -m scripts.predict_board
```

## Generate Training Data

Run:

```bash
python -m scripts.generate_dataset
```

This creates:

```text
data/X_variable.npy
data/y_variable.npy
```

The dataset contains randomly generated LRC board states and Monte Carlo-estimated win probabilities.

The dataset includes both:

* general random board states,
* late-game board states.

Late-game states are intentionally included because they are harder for the model to learn.

## Train the Model

Run:

```bash
python -m scripts.train_model
```

This trains the neural network and saves it to:

```text
models/lrc_variable_player_model.pt
```

## Test One Board Against Monte Carlo

Run:

```bash
python -m scripts.test_prediction
```

This compares the model's prediction against a fresh Monte Carlo simulation for one hardcoded board state.

Example output:

```text
Model prediction:
Player 0: 0.2437
Player 1: 0.1365
Player 2: 0.1054
Player 3: 0.1101
Player 4: 0.1095
Player 5: 0.1161
Player 6: 0.1787

Monte Carlo estimate:
Player 0: 0.2455
Player 1: 0.1462
Player 2: 0.1053
Player 3: 0.0935
Player 4: 0.1030
Player 5: 0.1308
Player 6: 0.1757
```

## Evaluate the Model

Run:

```bash
python -m scripts.evaluate_model
```

This tests the model on many random boards and compares the predictions against Monte Carlo estimates.

The script also saves evaluation results to:

```text
data/evaluation_results.csv
```

Example evaluation:

```text
Overall evaluation:
Average absolute error: 0.0061
Median absolute error:  0.0048
Max absolute error:     0.0333
```

This means the model is usually within about 0.5 to 1 percentage point per player, with the worst tested error around 3 to 4 percentage points.

## Predict a Custom Board

Run:

```bash
python -m scripts.predict_board
```

Then enter a board state:

```text
Enter chip counts, example [3, 3, 3, 3]: [0, 0, 1, 0, 0, 0, 2]
Enter current player index, example 0: 2
```

The script will output the model's predicted win probabilities.

This script does not run Monte Carlo. It only uses the trained model, so it is fast.

## Visual Analysis

The notebook in `notebooks/model_analysis.ipynb` can be used to create visualizations from the saved evaluation CSV.

Useful plots include:

* model predictions vs. Monte Carlo estimates,
* distribution of absolute prediction error,
* average error by total chips remaining,
* average error by number of players still holding chips,
* average error by game size.

## Current Model Performance

The current model performs well on most board states.

Recent evaluation result:

```text
Average absolute error: 0.0061
Median absolute error:  0.0048
Max absolute error:     0.0333
```

The largest errors tend to happen in extreme late-game states where only two players have chips remaining. These states are very sensitive to turn order and neighbor position.

## Error Analysis

The model performs best on fuller board states and has higher error in sparse late-game states.

The scatter plot below compares model predictions against Monte Carlo estimates. Most points lie close to the diagonal line, showing that the model's predictions generally align well with Monte Carlo simulation results.

![Model predictions vs Monte Carlo estimates](visualizations/model_vs_monte_carlo.png)

The clearest pattern is that prediction error increases when fewer players still have chips. This makes sense because late-game LRC states are more sensitive to single die rolls. When only two or three players have chips, one `L`, `R`, or `C` result can significantly change the outcome.

![Average error by number of players still holding chips](visualizations/error_by_players_with_chips.png)

In the evaluation set, the model had the highest average error when only 2 or 3 players still had chips. Error decreased as more players remained active.

## Limitations

* The model is trained on Monte Carlo estimates, not exact probabilities.
* Monte Carlo labels contain some sampling noise.
* Extreme late-game states are the hardest to approximate.
* The model currently assumes 3 starting chips per player.
* The model currently supports 4 to 8 players.
* The model assumes standard LRC rules.

## Future Improvements

Possible next steps:

* Add a larger training dataset.
* Add more Monte Carlo simulations per training board.
* Compare against an exact Markov chain solution.
* Build a small web app or command-line interface.
* Add more detailed evaluation plots using the saved CSV results.
* Plot prediction error by number of players.
* Plot prediction error by total chips remaining.
* Try a graph neural network or transformer-based architecture for circular board structure.
