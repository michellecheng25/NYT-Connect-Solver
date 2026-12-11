from src.scoring.scorer import COMBINATIONS


def greedy_search(scores):
    """Pick the highest-scoring available group until all words are used."""
    # Preserve candidate order when scores tie, as in the original experiments.
    ranked = sorted(
        range(len(COMBINATIONS)),
        key=lambda i: scores[i],
        reverse=True,
    )

    selected = []
    used_words = set()

    for i in ranked:
        group = frozenset(COMBINATIONS[i])

        # Skip groups containing any already-selected words.
        if group & used_words:
            continue

        selected.append(group)
        used_words.update(group)

        if len(selected) == 4:
            break

    return selected
