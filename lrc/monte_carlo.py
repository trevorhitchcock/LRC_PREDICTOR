import numpy as np

from lrc.simulator import simulate_game


def estimate_win_probabilities(chips, current_player=0, num_simulations=10_000):
    """
    Estimate each player's probability of winning from a board state.
    """
    num_players = len(chips)
    wins = np.zeros(num_players)

    for _ in range(num_simulations):
        winning_player = simulate_game(chips, current_player)
        wins[winning_player] += 1

    return wins / num_simulations