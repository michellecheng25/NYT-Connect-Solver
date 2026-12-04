import numpy as np
from scipy.optimize import linear_sum_assignment

def random_grouping(rng):
    """Randomly split board positions 0-15 into four groups of four."""
    positions = list(range(16))
    rng.shuffle(positions)
    return [frozenset(positions[i:i + 4]) for i in range(0, 16, 4)]

def _balanced_kmeans_once(X, rng, max_iters=50):
    centers = X[rng.sample(range(16), 4)]
    assignment = None

    for _ in range(max_iters):
        # Give each center 4 slots, then assign words to slots
        # for the highest total similarity.
        similarity = X @ centers.T
        _, slots = linear_sum_assignment(-np.repeat(similarity, 4, axis=1))
        new_assignment = slots // 4

        if assignment is not None and np.array_equal(new_assignment, assignment):
            break
        assignment = new_assignment

        centers = np.array([X[assignment == c].mean(axis=0) for c in range(4)])
        centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-9)

    tightness = float((X * centers[assignment]).sum())
    return assignment, tightness

def kmeans_grouping(vectors, rng, n_starts=100):
    """Split 16 word vectors into four groups of four with equal-size k-means."""
    X = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    best_assignment, best_tightness = None, -np.inf

    for _ in range(n_starts):
        assignment, tightness = _balanced_kmeans_once(X, rng)
        if tightness > best_tightness:
            best_assignment, best_tightness = assignment, tightness

    return [frozenset(np.flatnonzero(best_assignment == c).tolist()) for c in range(4)]
