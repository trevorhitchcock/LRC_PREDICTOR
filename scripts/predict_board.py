import ast
import torch

from lrc.features import board_to_player_features
from lrc.model import LRCVariablePlayerModel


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

    chips_input = input("Enter chip counts, example [3, 3, 3, 3]: ")
    current_player_input = input("Enter current player index, example 0: ")

    chips = ast.literal_eval(chips_input)
    current_player = int(current_player_input)

    if not isinstance(chips, list):
        raise ValueError("Chips must be entered as a list, like [3, 3, 3, 3].")

    if len(chips) < 4 or len(chips) > 8:
        raise ValueError("This model supports 4 to 8 players.")

    if current_player < 0 or current_player >= len(chips):
        raise ValueError("Current player index is out of range.")

    probabilities = predict_win_probabilities(
        model=model,
        chips=chips,
        current_player=current_player
    )

    print()
    print("Board state:")
    print("chips:", chips)
    print("current player:", current_player)
    print()

    print("Predicted win probabilities:")
    for player_idx, probability in enumerate(probabilities):
        print(f"Player {player_idx}: {probability:.4f} ({probability * 100:.2f}%)")


if __name__ == "__main__":
    main()