DIE_FACES = ["L", "R", "C", ".", ".", "."]


def is_terminal(chips):
    """
    The game ends when exactly one player has chips remaining.
    """
    return sum(c > 0 for c in chips) == 1


def get_winner(chips):
    """
    Return the index of the only player with chips.
    """
    alive_players = [i for i, chip_count in enumerate(chips) if chip_count > 0]

    if len(alive_players) != 1:
        raise ValueError("Game is not terminal yet.")

    return alive_players[0]