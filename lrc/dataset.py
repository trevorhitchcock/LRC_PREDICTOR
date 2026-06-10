import random
import numpy as np

from lrc.rules import is_terminal
from lrc.monte_carlo import estimate_win_probabilities


def random_board_state(
    min_players=4,
    max_players=8,
    starting_chips_per_player=3
):
    """
    Generate a random non-terminal LRC board state.

    This creates a general board state, not specifically a late-game state.
    """
    num_players = random.randint(min_players, max_players)

    total_starting_chips = num_players * starting_chips_per_player
    total_remaining_chips = random.randint(2, total_starting_chips)

    chips = [0] * num_players

    for _ in range(total_remaining_chips):
        player = random.randrange(num_players)
        chips[player] += 1

    if is_terminal(chips):
        return random_board_state(
            min_players=min_players,
            max_players=max_players,
            starting_chips_per_player=starting_chips_per_player
        )

    current_player = random.randrange(num_players)

    return chips, current_player


def random_late_game_board_state(
    min_players=4,
    max_players=8,
    max_total_remaining_chips=5
):
    """
    Generate a random non-terminal late-game board state.

    Late-game boards have:
        - only 2 or 3 players with chips
        - a small number of total chips remaining

    Example:
        [0, 0, 1, 0, 2, 0]
        [0, 0, 0, 1, 1, 0, 0]
        [2, 0, 0, 0, 1]
    """
    num_players = random.randint(min_players, max_players)

    num_alive_players = random.choice([2, 3])
    alive_players = random.sample(range(num_players), num_alive_players)

    total_remaining_chips = random.randint(
        num_alive_players,
        max_total_remaining_chips
    )

    chips = [0] * num_players

    # Give each alive player at least one chip
    for player in alive_players:
        chips[player] = 1

    # Distribute any leftover chips among alive players
    remaining_extra_chips = total_remaining_chips - num_alive_players

    for _ in range(remaining_extra_chips):
        player = random.choice(alive_players)
        chips[player] += 1

    if is_terminal(chips):
        return random_late_game_board_state(
            min_players=min_players,
            max_players=max_players,
            max_total_remaining_chips=max_total_remaining_chips
        )

    current_player = random.randrange(num_players)

    return chips, current_player


def generate_dataset(
    num_states=1_000,
    min_players=4,
    max_players=8,
    starting_chips_per_player=3,
    simulations_per_state=2_000,
    late_game_fraction=0.30
):
    """
    Generate variable-player training examples.

    Most boards are normal random boards.
    Some boards are intentionally late-game boards.

    X contains:
        [
            [chips, current_player],
            [chips, current_player],
            ...
        ]

    y contains:
        [
            [P0, P1, P2, ...],
            [P0, P1, P2, ...],
            ...
        ]
    """
    X = []
    y = []

    for i in range(num_states):
        use_late_game_board = random.random() < late_game_fraction

        if use_late_game_board:
            chips, current_player = random_late_game_board_state(
                min_players=min_players,
                max_players=max_players
            )
        else:
            chips, current_player = random_board_state(
                min_players=min_players,
                max_players=max_players,
                starting_chips_per_player=starting_chips_per_player
            )

        probabilities = estimate_win_probabilities(
            chips=chips,
            current_player=current_player,
            num_simulations=simulations_per_state
        )

        X.append([chips, current_player])
        y.append(probabilities)

        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{num_states} board states")

    return np.array(X, dtype=object), np.array(y, dtype=object)