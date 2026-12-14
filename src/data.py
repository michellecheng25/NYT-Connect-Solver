from datasets import load_dataset


def load_puzzles():
    """Return complete puzzles sorted by date, oldest first.

    Each puzzle is a dict:
        id      int
        date    "YYYY-MM-DD"
        words   list of 16 strings, in board order
        groups  list of 4 sets of word indices (true groups)
        levels (difficulty)  list of 4 ints, based on difficulty of groups
    """

    df = load_dataset("eric27n/NYT-Connections")["train"].to_pandas()
    puzzles = []

    # Each dataset row is one word; Game ID gathers the 16-word board.
    for gid, g in df.groupby("Game ID"):
        # Both candidates and answers refer to these positions, from 0 to 15.
        g = g.sort_values(["Starting Row", "Starting Column"]).reset_index(drop=True)

        # Require a full board and four answer categories.
        if len(g) != 16 or g["Group Name"].nunique() != 4:
            continue

        # Remove surrounding whitespace.
        words = [str(w).strip() for w in g["Word"]]

        # Skip puzzles with empty words, repeated words, or uneven groups.
        if (
            any(not word for word in words)
            or len({word.casefold() for word in words}) != 16
            or not g.groupby("Group Name").size().eq(4).all()
        ):
            continue

        group_names, groups, levels = [], [], []
        # Answers use positions in the words list, not copied word strings.
        for name, row in g.groupby("Group Name"):
            group_names.append(name)
            groups.append(frozenset(row.index.tolist()))
            levels.append(int(row["Group Level"].iloc[0]))

        # Each stored answer must contain exactly four positions.
        if any(len(group) != 4 for group in groups):
            continue

        puzzles.append({
            "id": int(gid),
            "date": str(g["Puzzle Date"].iloc[0]),
            "group_names": group_names,
            "words": words,
            "groups": groups,
            "levels": levels,
        })
    # Chronological order is needed for the later 70/15/15 split.
    puzzles.sort(key=lambda p: p["date"])
    return puzzles


# Split whole puzzles by date so candidates from one board stay together.
def date_split(puzzles, train=0.70, val=0.15):
    """Split an oldest-first list into training, validation, and testing."""
    n = len(puzzles)
    a, b = int(n * train), int(n * (train + val))
    return puzzles[:a], puzzles[a:b], puzzles[b:]


def view_puzzles():
    """Print the first puzzle's answers for a quick data check."""
    for puzzle in load_puzzles()[:1]:
        print(puzzle["date"])
        for i, group in enumerate(puzzle["groups"]):
            level = puzzle["levels"][i]
            print(f'{puzzle["group_names"][i]} (level {level}): ', end="")
            for idx in sorted(group):
                print(puzzle["words"][idx], end=" ")
            print()
