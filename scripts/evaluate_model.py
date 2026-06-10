import csv
import numpy as np
import torch

from lrc.dataset import random_board_state
from lrc.features import board_to_player_features
from lrc.model import LRCVariablePlayerModel
from lrc.monte_carlo import estimate_win_probabilities


def predict_win_probabilities(model, chips, current_player):
    features = board_to_player_features(
        chips=chips,
        current_player=current_player,
        starting_chips_per_player=3
    )

    board_tensor = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        probabilities = model(board_tensor).numpy()

    return probabilities


def main():
    model = LRCVariablePlayerModel(
        num_features=13,
        hidden_dim=64
    )

    model.load_state_dict(
        torch.load("models/lrc_variable_player_model.pt")
    )

    model.eval()

    num_test_boards = 100
    simulations_per_board = 50_000

    all_absolute_errors = []
    evaluation_rows = []
    worst_board = None
    worst_board_max_error = -1

    for i in range(num_test_boards):
        chips, current_player = random_board_state(
            min_players=4,
            max_players=8,
            starting_chips_per_player=3
        )

        model_probs = predict_win_probabilities(
            model=model,
            chips=chips,
            current_player=current_player
        )

        monte_carlo_probs = estimate_win_probabilities(
            chips=chips,
            current_player=current_player,
            num_simulations=simulations_per_board
        )

        absolute_errors = np.abs(model_probs - monte_carlo_probs)

        num_players = len(chips)
        total_chips_remaining = sum(chips)
        num_players_with_chips = sum(c > 0 for c in chips)

        for player_idx in range(num_players):
            evaluation_rows.append({
                "board_index": i,
                "num_players": num_players,
                "total_chips_remaining": total_chips_remaining,
                "num_players_with_chips": num_players_with_chips,
                "player_index": player_idx,
                "player_chips": chips[player_idx],
                "current_player": current_player,
                "model_probability": model_probs[player_idx],
                "monte_carlo_probability": monte_carlo_probs[player_idx],
                "absolute_error": absolute_errors[player_idx],
            })

        mean_error = np.mean(absolute_errors)
        max_error = np.max(absolute_errors)

        all_absolute_errors.extend(absolute_errors)

        if max_error > worst_board_max_error:
            worst_board_max_error = max_error
            worst_board = {
                "chips": chips,
                "current_player": current_player,
                "model_probs": model_probs,
                "monte_carlo_probs": monte_carlo_probs,
                "absolute_errors": absolute_errors,
                "mean_error": mean_error,
                "max_error": max_error,
            }

        print(
            f"Board {i + 1}/{num_test_boards} | "
            f"mean error: {mean_error:.4f} | "
            f"max error: {max_error:.4f}"
        )

    all_absolute_errors = np.array(all_absolute_errors)

    csv_path = "data/evaluation_results.csv"

    with open(csv_path, mode="w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "board_index",
                "num_players",
                "total_chips_remaining",
                "num_players_with_chips",
                "player_index",
                "player_chips",
                "current_player",
                "model_probability",
                "monte_carlo_probability",
                "absolute_error",
            ]
        )

        writer.writeheader()
        writer.writerows(evaluation_rows)

    print(f"Saved evaluation results to {csv_path}")

    
    print()
    print("Overall evaluation:")
    print(f"Average absolute error: {np.mean(all_absolute_errors):.4f}")
    print(f"Median absolute error:  {np.median(all_absolute_errors):.4f}")
    print(f"Max absolute error:     {np.max(all_absolute_errors):.4f}")

    print()
    print("Worst board:")
    print("chips:", worst_board["chips"])
    print("current player:", worst_board["current_player"])
    print()

    print("Player | Model | Monte Carlo | Abs Error")
    for player_idx in range(len(worst_board["chips"])):
        print(
            f"{player_idx:>6} | "
            f"{worst_board['model_probs'][player_idx]:.4f} | "
            f"{worst_board['monte_carlo_probs'][player_idx]:.4f} | "
            f"{worst_board['absolute_errors'][player_idx]:.4f}"
        )


if __name__ == "__main__":
    main()