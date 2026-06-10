import os
import numpy as np

from lrc.dataset import generate_dataset


def main():
    os.makedirs("data", exist_ok=True)

    X, y = generate_dataset(
        num_states=10_000,
        min_players=4,
        max_players=8,
        starting_chips_per_player=3,
        simulations_per_state=5_000
    )

    np.save("data/X_variable.npy", X)
    np.save("data/y_variable.npy", y)

    print("Saved dataset:")
    print("X:", X.shape)
    print("y:", y.shape)
    print("Saved to data/X_variable.npy and data/y_variable.npy")


if __name__ == "__main__":
    main()