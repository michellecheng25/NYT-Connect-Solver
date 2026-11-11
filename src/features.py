import os
import numpy as np
from src.embeddings import get_embedding
from src.scorer import COMBINATIONS

# (1820, 4) board positions of the words in every candidate group
GROUPS = np.array(COMBINATIONS)

# labels for candidate groups
# easy is no 3 words share a real group
# hard means 3 words in one group and one imposter
# true means 4 words in a correct group
EASY, HARD, TRUE = 0, 1, 2


def word_features(words, wv):
    """
    16 words -> (16, dim + 1) array.
    each row is the word's normalized vector plus a 1 at the end if the word
    was missing from the embedding (its vector is all zeros).
    """
    V = wv.vectors(words)
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    missing = (norms == 0).astype(np.float32)
    V = V / (norms + 1e-9)
    return np.hstack([V, missing]).astype(np.float32)


def group_labels(groups):
    """
    label all 1820 candidate groups of a puzzle:
        TRUE  the group is one of the 4 real groups
        HARD  3 words from one real group + 1 decoy ("one away")
        EASY  everything else
    """
    # owner[i] = which real group word i belongs to
    owner = np.empty(16, dtype=int)
    for g, members in enumerate(groups):
        owner[list(members)] = g

    ids = owner[GROUPS]  # (1820, 4)
    #most words any candidate shares with a single real group
    most = np.max([(ids == g).sum(axis=1) for g in range(4)], axis=0)

    labels = np.full(len(GROUPS), EASY)
    labels[most == 3] = HARD
    labels[most == 4] = TRUE
    return labels


def load_features(puzzles, name, cache_dir="data"):
    """
    returns X (n, 16, dim + 1) word features and y (n, 1820) group labels.
    embeddings are slow to load, so results are saved to data/ after the first run.
    """
    path = os.path.join(cache_dir, f"features_{name}.npz")
    ids = np.array([p["id"] for p in puzzles])

    if os.path.exists(path):
        cache = np.load(path)
        #only reuse the cache if it was built from the same puzzles
        if np.array_equal(cache["ids"], ids):
            return cache["X"], cache["y"]

    wv = get_embedding(name)
    X = np.stack([word_features(p["words"], wv) for p in puzzles])
    y = np.stack([group_labels(p["groups"]) for p in puzzles])
    print(f"words missing from {name}: {wv.missing}/{wv.total}")

    np.savez_compressed(path, ids=ids, X=X, y=y)
    return X, y
