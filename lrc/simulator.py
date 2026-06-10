import random

from lrc.rules import DIE_FACES, is_terminal, get_winner


def play_turn(chips, current_player):
    """
    Simulate one player's turn.

    Parameters
    ----------
    chips : tuple[int]
        Number of chips held by each player.

    current_player : int
        Index of the player whose turn it is.

    Returns
    -------
    tuple[tuple[int], int]
        Updated chips and next player index.
    """
    chips = list(chips)
    num_players = len(chips)

    if is_terminal(chips):
        return tuple(chips), current_player

    num_dice = min(3, chips[current_player])

    for _ in range(num_dice):
        roll = random.choice(DIE_FACES)

        if roll == "L":
            chips[current_player] -= 1
            chips[(current_player - 1) % num_players] += 1

        elif roll == "R":
            chips[current_player] -= 1
            chips[(current_player + 1) % num_players] += 1

        elif roll == "C":
            chips[current_player] -= 1

        # "." means keep the chip

    next_player = (current_player + 1) % num_players

    return tuple(chips), next_player


def simulate_game(chips, current_player=0):
    """
    Simulate a full LCR game from a board state.

    Returns
    -------
    int
        Index of the winning player.
    """
    chips = tuple(chips)

    while not is_terminal(chips):
        chips, current_player = play_turn(chips, current_player)

    return get_winner(chips)