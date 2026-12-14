"""Plain embedding-similarity baseline."""

import itertools
import numpy as np

# Word positions, not text: features, labels, and scores share this order.
COMBINATIONS = list(itertools.combinations(range(16), 4))

# Six pairs within each four-word group.
PAIRS = list(itertools.combinations(range(4), 2))


def plain_similarity(words, wv):
    """Return one average cosine-similarity score per candidate group."""

    # Reject incomplete boards before looking up vectors.
    if len(words) != 16:
        raise ValueError("Expected exactly 16 words.")

    vectors = wv.vectors(words)

    # Divide by length so dot products measure cosine similarity.
    vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)

    # Entry [i, j] is the similarity between board words i and j.
    similarities = vectors @ vectors.T

    # Average the six pair scores within each candidate.
    scores = []
    for group in COMBINATIONS:
        pair_sims = []
        for i, j in PAIRS:
            pair_sims.append(similarities[group[i], group[j]])
        scores.append(np.mean(pair_sims))

    return np.array(scores)
