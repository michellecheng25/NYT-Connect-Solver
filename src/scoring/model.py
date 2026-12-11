"""Small neural network for scoring four-word candidates."""

from torch import nn


class GroupScorer(nn.Module):
    """Score a row of mean, spread, and pair-similarity features."""
    def __init__(self, input_dim):
        super().__init__()
        # Keep these layer sizes fixed when loading existing checkpoints.
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        # The loss handles sigmoid during training; search uses raw scores.
        return self.network(features).squeeze(-1)
