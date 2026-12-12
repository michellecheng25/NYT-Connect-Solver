"""Prepare candidate groups for the set-based network."""

import numpy as np

from src.scoring.scorer import COMBINATIONS


def candidate_vectors(vectors, candidate_indices=None):
    """Return four normalized word vectors per candidate, in label order."""
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2 or vectors.shape[0] != 16:
        raise ValueError("Expected a vector array with 16 rows.")

    # Normalize word vectors, keeping missing zero vectors safe.
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(lengths, 1e-9)

    # Use the same candidate positions as the labels and feature-based model.
    candidates = np.asarray(COMBINATIONS)

    if candidate_indices is not None:
        candidates = candidates[candidate_indices]

    # Keep all four vectors: the set model learns before averaging them.
    return vectors[candidates]
