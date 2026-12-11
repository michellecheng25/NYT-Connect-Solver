"""Score a group by learning from its four word vectors."""

from torch import nn


class SetGroupScorer(nn.Module):
    """Transform each word, average the outputs, then score the group."""
    def __init__(self, embedding_dim):
        super().__init__()

        # The same layers process each of the four words.
        self.word_network = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        # Score the combined representation of the group.
        self.group_network = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, groups):
        # Linear layers act on the last dimension of every word vector.
        word_features = self.word_network(groups)

        # Average across words, so their order doesn't matter.
        group_features = word_features.mean(dim=1)

        # Remove the last dimension to return one raw score per candidate.
        return self.group_network(group_features).squeeze(-1)
