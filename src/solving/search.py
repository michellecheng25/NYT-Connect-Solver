from src.scoring.scorer import COMBINATIONS


def greedy_search(scores):
    """Pick the highest-scoring available group until all words are used."""
    # Sort by score; tied candidates keep their original order.
    ranked = sorted(
        range(len(COMBINATIONS)),
        key=lambda i: scores[i],
        reverse=True,
    )

    selected = []
    used_words = set()

    for i in ranked:
        group = frozenset(COMBINATIONS[i])

        # Once picked, a word cannot appear in another group.
        if group & used_words:
            continue

        selected.append(group)
        used_words.update(group)

        if len(selected) == 4:
            break

    return selected
