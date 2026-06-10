import torch
import torch.nn as nn


class LRCVariablePlayerModel(nn.Module):
    """
    Variable-player LRC win probability model.

    Input:
        player_features with shape:
            (num_players, num_features)

        Example for a 5-player game:
            shape = (5, 13)

    Output:
        win probabilities with shape:
            (num_players,)

        Example for a 5-player game:
            [P0, P1, P2, P3, P4]

    The same neural network is applied to each player row.
    It produces one score per player.
    Then softmax converts those scores into win probabilities.
    """

    def __init__(self, num_features=13, hidden_dim=64):
        super().__init__()

        self.player_scorer = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, player_features):
        """
        Parameters
        ----------
        player_features : torch.Tensor
            Shape:
                (num_players, num_features)

        Returns
        -------
        torch.Tensor
            Shape:
                (num_players,)
        """
        scores = self.player_scorer(player_features)

        # scores shape is currently (num_players, 1)
        # squeeze makes it (num_players,)
        scores = scores.squeeze(-1)

        probabilities = torch.softmax(scores, dim=0)

        return probabilities