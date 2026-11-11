"""
Does training help most on the hardest (purple) groups?

    python by_difficulty.py
    python by_difficulty.py --embedding glove --hard-weight 3

For every real group in the validation puzzles, find where it ranks among the
1,820 candidate groups, then average by difficulty color. Compares plain
similarity against the trained models from train.py (averaged over seeds).
"""
import argparse
import glob
import numpy as np
from src.data import load_puzzles, date_split
from src.features import load_features
from src.model import load_scorer
from src.scorer import COMBINATIONS
from train import plain_scores, predict
import torch

COLORS = ["yellow", "green", "blue", "purple"]
GROUP_INDEX = {g: k for k, g in enumerate(COMBINATIONS)}


def group_ranks(scores, puzzles):
    """
    scores: (n puzzles, 1820). returns ranks and levels of every real group,
    each (n puzzles * 4,). rank 1 = the scorer's best group.
    """
    ranks, levels = [], []
    for s, p in zip(scores, puzzles):
        for group, level in zip(p["groups"], p["levels"]):
            k = GROUP_INDEX[tuple(sorted(group))]
            ranks.append(1 + (s > s[k]).sum())  # how many groups beat it
            levels.append(level)
    return np.array(ranks), np.array(levels)


def by_color(ranks, levels):
    """average rank and % in top 10 for each color"""
    return {lv: (ranks[levels == lv].mean(), (ranks[levels == lv] <= 10).mean() * 100)
            for lv in range(4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", default="glove")
    parser.add_argument("--hard-weight", type=float, default=3)
    args = parser.parse_args()

    puzzles = load_puzzles()
    X, _ = load_features(puzzles, args.embedding)
    _, val, _ = date_split(np.arange(len(puzzles)))
    val_puzzles = [puzzles[i] for i in val]
    X_val = X[val]

    plain = by_color(*group_ranks(plain_scores(X_val), val_puzzles))

    #one result per trained seed, so we can show the spread
    paths = sorted(glob.glob(f"results/{args.embedding}_hw{args.hard_weight:g}_seed*.pt"))
    if not paths:
        print(f"no trained models for {args.embedding}, run train.py first")
        return
    trained = [by_color(*group_ranks(predict(load_scorer(p), torch.tensor(X_val)), val_puzzles))
               for p in paths]

    print(f"{args.embedding}, hard weight {args.hard_weight:g}, {len(paths)} seeds, "
          f"{len(val_puzzles)} validation puzzles ({len(val_puzzles)} groups per color)\n")
    print(f"{'color':<8} {'avg rank (lower is better)':^36}   {'% of groups in top 10':^30}")
    print(f"{'':<8} {'plain':>8} {'trained':>15} {'gain':>8}   {'plain':>7} {'trained':>14} {'gain':>6}")
    print("-" * 80)
    for lv in range(4):
        r = np.array([t[lv][0] for t in trained])
        top = np.array([t[lv][1] for t in trained])
        print(f"{COLORS[lv]:<8} {plain[lv][0]:>8.0f} {r.mean():>8.0f} ± {r.std():<4.0f} {plain[lv][0] - r.mean():>+8.0f}   "
              f"{plain[lv][1]:>6.1f}% {top.mean():>7.1f}% ± {top.std():<3.1f} {top.mean() - plain[lv][1]:>+6.1f}")
    print("\ngain = how much training improved on plain similarity (positive = better)")


if __name__ == "__main__":
    main()
