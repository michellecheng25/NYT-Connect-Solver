
from datasets import load_dataset

def load_puzzles():
    """Return training puzzles sorted by date, oldest first.

    Each puzzle is a dict:
        id      int
        date    "YYYY-MM-DD"
        words   list of 16 strings, in board order
        groups  list of 4 sets of word indices (true groups)
        levels (difficulty)  list of 4 ints, based on difficulty of groups
    """
    
    df = load_dataset("eric27n/NYT-Connections")["train"].to_pandas()
    puzzles = []

    #group rows together into a game by game ID
    for gid, g in df.groupby("Game ID"):
        #puts the words in their original board order and assigns positions 0–15
        g = g.sort_values(["Starting Row", "Starting Column"]).reset_index(drop=True)

        #skip malformed puzzles (# words != 16, # of unique groups != 4)
        if len(g) != 16 or g["Group Name"].nunique() != 4:
            continue

        # clean words
        words = [str(w).strip() for w in g["Word"]]

        # Skip puzzles with empty words, repeated words, or uneven groups.
        if (
            any(not word for word in words)
            or len({word.casefold() for word in words}) != 16
            or not g.groupby("Group Name").size().eq(4).all()
        ):
            continue

        group_names, groups, levels = [], [], []
        #for each group in apuzzle, get the words and level
        for name, row in g.groupby("Group Name"):
            group_names.append(name)
            groups.append(frozenset(row.index.tolist()))
            levels.append(int(row["Group Level"].iloc[0]))

        #skip puzzles where a group doesn't have exactly 4 words (e.g. a 5/4/4/3 split)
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
    puzzles.sort(key=lambda p: p["date"])
    return puzzles

#split puzzle for train, val, and test
def date_split(puzzles, train=0.70, val=0.15):
    n = len(puzzles)
    a, b = int(n * train), int(n * (train + val))
    return puzzles[:a], puzzles[a:b], puzzles[b:]


def view_puzzles():
    for puzzle in load_puzzles()[:1]:
        print(puzzle["date"])
        for i, group in enumerate(puzzle["groups"]):
            level = puzzle["levels"][i]
            print(f'{puzzle["group_names"][i]} (level {level}): ', end="")
            for idx in sorted(group):
                print(puzzle["words"][idx], end=" ")
            print()

#view_puzzles()

