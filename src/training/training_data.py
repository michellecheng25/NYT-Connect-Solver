"""Create labels and sample candidate groups for NN training."""

import numpy as np

from src.scoring.scorer import COMBINATIONS


def group_labels(puzzle):
    """Label all 1,820 candidates: 1 for an exact answer, otherwise 0."""
    true_groups = {frozenset(group) for group in puzzle["groups"]}

    return np.array(
        [
            1.0 if frozenset(candidate) in true_groups else 0.0
            for candidate in COMBINATIONS
        ],
        dtype=np.float32,
    )


def sample_training_candidates(puzzle, rng, n_hard=2, n_other=2):
    """Select all correct groups and a sample of incorrect groups."""
    labels = group_labels(puzzle)
    # Include all four answers every epoch; vary the incorrect examples.
    positives = np.flatnonzero(labels == 1)

    hard_negatives = []
    other_negatives = []

    true_groups = [frozenset(group) for group in puzzle["groups"]]

    for index, candidate in enumerate(COMBINATIONS):
        if labels[index] == 1:
            continue

        candidate = frozenset(candidate)

        # A hard negative is one away: three true members and one distractor.
        if any(len(candidate & group) == 3 for group in true_groups):
            hard_negatives.append(index)
        else:
            other_negatives.append(index)

    selected = np.concatenate([
        positives,
        rng.choice(hard_negatives, size=n_hard, replace=False),
        rng.choice(other_negatives, size=n_other, replace=False),
    ])

    # Sampling is without replacement in a batch, but may repeat next epoch.
    rng.shuffle(selected)
    return selected
