"""Describe candidate groups using their word vectors."""

import numpy as np

from src.scoring.scorer import COMBINATIONS, PAIRS


def group_features(words, embedding):
    """Encode a board, then calculate features for all 1,820 groups."""
    if len(words) != 16:
        raise ValueError("Expected exactly 16 words.")

    return features_from_vectors(embedding.vectors(words))


def features_from_vectors(vectors, candidate_indices=None):
    """Build one row per candidate, or just the sampled training rows."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != 16:
        raise ValueError("Expected a vector array with 16 rows.")

    # Unit-length vectors make dot products equal cosine similarity.
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(lengths, 1e-9)

    # Never reorder candidates: row i must match label i and score i.
    candidates = np.asarray(COMBINATIONS)
    if candidate_indices is not None:
        candidates = candidates[candidate_indices]
    groups = vectors[candidates]

    # Summarize each vector coordinate across the four words.
    means = groups.mean(axis=1)
    spreads = groups.std(axis=1)

    # Normalized dot products give the six cosine similarities.
    pair_scores = []
    for first, second in PAIRS:
        similarity = (groups[:, first] * groups[:, second]).sum(axis=1)
        pair_scores.append(similarity)

    similarities = np.stack(pair_scores, axis=1)
    # Keep the six values in sorted order so rearranging words changes nothing.
    similarities.sort(axis=1)

    # 2 * vector size + 6: GloVe 206, SBERT 774, Numberbatch 606.
    return np.concatenate([means, spreads, similarities], axis=1).astype(np.float32)
