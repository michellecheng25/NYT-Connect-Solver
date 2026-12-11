"""Create labels and sample candidate groups for NN training."""

import numpy as np

from src.scoring.scorer import COMBINATIONS


def group_labels(puzzle):
    """Return 1 for correct groups and 0 for incorrect groups."""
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
    # Keep all four true groups and sample only from the wrong ones.
    positives = np.flatnonzero(labels == 1)

    hard_negatives = []
    other_negatives = []

    true_groups = [frozenset(group) for group in puzzle["groups"]]

    for index, candidate in enumerate(COMBINATIONS):
        if labels[index] == 1:
            continue

        candidate = frozenset(candidate)

        # Three words from a true group plus one distractor.
        if any(len(candidate & group) == 3 for group in true_groups):
            hard_negatives.append(index)
        else:
            other_negatives.append(index)

    selected = np.concatenate([
        positives,
        rng.choice(hard_negatives, size=n_hard, replace=False),
        rng.choice(other_negatives, size=n_other, replace=False),
    ])

    # Called again each epoch. Negatives may repeat across epochs.
    rng.shuffle(selected)
    return selected
