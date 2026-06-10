import numpy as np
import torch

from lrc.features import board_to_player_features, PLAYER_FEATURE_NAMES
from lrc.model import LRCVariablePlayerModel
from lrc.monte_carlo import estimate_win_probabilities


def predict_win_probabilities(model, chips, current_player):
    """
    Predict win probabilities for one board state.
    """
    features = board_to_player_features(
        chips=chips,
        current_player=current_player,
        starting_chips_per_player=3
    )

    board_tensor = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        probabilities = model(board_tensor).numpy()

    return probabilities, features


def main():
    model = LRCVariablePlayerModel(
        num_features=13,
        hidden_dim=64
    )

    model.load_state_dict(
        torch.load("models/lrc_variable_player_model.pt")
    )

    model.eval()

    chips = [8, 2, 0, 1, 4, 0, 3]
    current_player = 4

    model_probs, features = predict_win_probabilities(
        model=model,
        chips=chips,
        current_player=current_player
    )

    monte_carlo_probs = estimate_win_probabilities(
        chips=chips,
        current_player=current_player,
        num_simulations=100_000
    )

    print("Board state:")
    print("chips:", chips)
    print("current player:", current_player)
    print()

    print("Player features:")
    print(PLAYER_FEATURE_NAMES)

    for player_idx, row in enumerate(features):
        print(f"Player {player_idx}: {row}")

    print()

    print("Model prediction:")
    for player_idx, probability in enumerate(model_probs):
        print(f"Player {player_idx}: {probability:.4f}")

    print()

    print("Monte Carlo estimate:")
    for player_idx, probability in enumerate(monte_carlo_probs):
        print(f"Player {player_idx}: {probability:.4f}")


if __name__ == "__main__":
    main()