"""Small neural network for scoring four-word candidates."""

from torch import nn


class GroupScorer(nn.Module):
    """Score a row of mean, spread, and pair-similarity features."""

    def __init__(self, input_dim):
        super().__init__()
        # Saved checkpoints depend on these layer sizes and their order.
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        # Return a flat score array. BCEWithLogitsLoss handles sigmoid.
        return self.network(features).squeeze(-1)
