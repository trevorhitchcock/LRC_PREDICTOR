import numpy as np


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


def board_to_player_features(chips, current_player, starting_chips_per_player=3):
    """
    Convert one board state into one feature row per player.

    Example input:
        chips = [8, 2, 0, 1, 4, 0, 3]
        current_player = 4

    Output shape:
        (num_players, 13)

    Each row represents one player.

    Feature columns, in order:

        0. player_chips_divided_by_starting_chips_per_player
           This player's chip count divided by the normal starting chip count.
           This helps the model understand how many dice the player can roll.
           Example:
               3 chips / 3 = 1.0
               6 chips / 3 = 2.0

        1. player_share_of_remaining_chips
           This player's share of all chips still held by players.
           Example:
               chips = [3, 1, 0, 5]
               total remaining = 9
               player 0 share = 3 / 9

        2. left_neighbor_chips_divided_by_starting_chips_per_player
           Chips held by the player to the left, divided by starting chips per player.
           Important because chips can be passed left.

        3. right_neighbor_chips_divided_by_starting_chips_per_player
           Chips held by the player to the right, divided by starting chips per player.
           Important because chips can be passed right.

        4. is_current_player
           1 if this row represents the current player, else 0.

        5. turns_until_player_normalized
           Number of turns until this player acts, divided by num_players.
           Current player = 0.
           Next player = 1 / num_players.
           Previous player = (num_players - 1) / num_players.

        6. total_chips_remaining_divided_by_total_starting_chips
           Total chips still held by players divided by total starting chips.
           This tells the model how far along the game is.

        7. max_chips_any_player_divided_by_starting_chips_per_player
           Largest chip count held by any player divided by starting chips per player.

        8. num_players_normalized
           Number of players divided by 8.
           Since this model handles 4 to 8 players, 8 is the max.

        9. num_players_with_chips_normalized
           Number of players with at least one chip divided by num_players.
    """
    num_players = len(chips)
    total_starting_chips = num_players * starting_chips_per_player

    total_chips_remaining = sum(chips)
    max_chips = max(chips)
    num_players_with_chips = sum(c > 0 for c in chips)

    rows = []

    for player_idx, player_chips in enumerate(chips):
        is_current_player = 1 if player_idx == current_player else 0

        turns_until_player = (player_idx - current_player) % num_players

        left_neighbor_idx = (player_idx - 1) % num_players
        right_neighbor_idx = (player_idx + 1) % num_players

        left_neighbor_chips = chips[left_neighbor_idx]
        right_neighbor_chips = chips[right_neighbor_idx]

        is_player_alive = 1 if player_chips > 0 else 0
        player_has_exactly_one_chip = 1 if player_chips == 1 else 0
        only_two_players_have_chips = 1 if num_players_with_chips == 2 else 0

        row = [
            player_chips / starting_chips_per_player,
            player_chips / total_chips_remaining,
            left_neighbor_chips / starting_chips_per_player,
            right_neighbor_chips / starting_chips_per_player,
            is_current_player,
            turns_until_player / num_players,
            total_chips_remaining / total_starting_chips,
            max_chips / starting_chips_per_player,
            num_players / 8,
            num_players_with_chips / num_players,
            is_player_alive,
            player_has_exactly_one_chip,
            only_two_players_have_chips,
        ]

        rows.append(row)

    return np.array(rows, dtype=np.float32)


def featurize_variable_boards(X, starting_chips_per_player=3):
    """
    Convert many raw board states into a list of feature arrays.

    Each element in X should look like:
        [chips, current_player]

    Example:
        [
            [[3, 3, 3, 3], 0],
            [[2, 0, 4, 1, 3], 2]
        ]

    Returns:
        list[np.ndarray]

    Each array has shape:
        (num_players, 13)

    The 13 feature columns are defined by PLAYER_FEATURE_NAMES.
    """
    feature_boards = []

    for chips, current_player in X:
        features = board_to_player_features(
            chips=chips,
            current_player=current_player,
            starting_chips_per_player=starting_chips_per_player
        )

        feature_boards.append(features)

    return feature_boards