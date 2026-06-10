import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from lrc.features import featurize_variable_boards
from lrc.model import LRCVariablePlayerModel


def main():
    os.makedirs("models", exist_ok=True)

    X = np.load("data/X_variable.npy", allow_pickle=True)
    y = np.load("data/y_variable.npy", allow_pickle=True)

    feature_boards = featurize_variable_boards(
        X,
        starting_chips_per_player=3
    )

    target_probabilities = [
        np.array(probabilities, dtype=np.float32)
        for probabilities in y
    ]

    model = LRCVariablePlayerModel(
        num_features=13,
        hidden_dim=64
    )

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    num_epochs = 50

    for epoch in range(num_epochs):
        model.train()

        total_loss = 0.0

        for board_features, target_probs in zip(feature_boards, target_probabilities):
            board_tensor = torch.tensor(board_features, dtype=torch.float32)
            target_tensor = torch.tensor(target_probs, dtype=torch.float32)

            predicted_probs = model(board_tensor)

            loss = loss_fn(predicted_probs, target_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(feature_boards)

        print(f"Epoch {epoch + 1}/{num_epochs}, loss: {average_loss:.6f}")

    torch.save(model.state_dict(), "models/lrc_variable_player_model.pt")

    print("Saved model to models/lrc_variable_player_model.pt")


if __name__ == "__main__":
    main()