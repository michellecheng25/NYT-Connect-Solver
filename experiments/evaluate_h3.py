"""
Hypothesis 3: does a player that updates its probabilities after each feedback
(correct / one away / wrong) do better than one that ignores the feedback?

    python evaluate_h3.py --sweep                      # pick the temperature on validation puzzles
    python evaluate_h3.py                              # plain Numberbatch, all puzzles
    python evaluate_h3.py --embedding glove --split test

Both players use the same probabilities over all 2,627,625 full boards and guess the
most confident group first. Real game rules: a guess is correct, one away, or wrong,
and the game ends after 4 correct groups or 4 mistakes.
"""
import argparse
import csv
import os
import numpy as np
import torch
from src.data import load_puzzles, date_split
from src.embeddings import get_embedding
from src.scoring.scorer import plain_similarity
from src.scoring.features import features_from_vectors
from src.scoring.model import GroupScorer
from src.solving.solvers import play_boards, play, board_totals
from experiments.evaluate_h2 import bootstrap_ci, paired_test, fmt

COLORS = ["yellow", "green", "blue", "purple"]
METRICS = ["groups_found", "won", "mistakes"]
PLAYERS = [("greedy", "greedy (ref)"), ("static", "no feedback"), ("feedback", "feedback")]
TEMPERATURES = [0.01, 0.02, 0.05, 0.1, 0.2]

# Selected checkpoints from the earlier NN experiments.
CHECKPOINTS = {
    "glove": "models/glove_group_scorer.pt",
    "sbert": "models/sbert_group_scorer.pt",
    "numberbatch": "models/numberbatch_group_scorer_more_negatives.pt",
}


def score_puzzle(words, wv, model=None):
    """Use similarity or a saved NN to score the candidate groups."""
    if model is None:
        return plain_similarity(words, wv)

    features = features_from_vectors(wv.vectors(words))
    # Only predict scores; the saved weights do not change.
    with torch.no_grad():
        return model(torch.from_numpy(features)).cpu().numpy()


def run(scores, truth, player, temperature, totals=None):
    if player == "greedy":
        r = play(scores, truth)
    else:
        r = play_boards(scores, truth, temperature, use_feedback=(player == "feedback"), totals=totals)
    r["won"] = int(r["won"])
    r["found"] = [any(g == guess and fb == "correct" for guess, fb in r["history"]) for g in truth]
    return r


def sweep(puzzles, wv, model=None):
    """groups found on the validation puzzles for each temperature"""
    rs = {(t, pl): [] for t in TEMPERATURES for pl in ["static", "feedback"]}
    for p in puzzles:
        scores = score_puzzle(p["words"], wv, model)
        # the slow part; it doesn't depend on the temperature
        totals = board_totals(scores)
        for t, pl in rs:
            rs[(t, pl)].append(run(scores, p["groups"], pl, t, totals))
    print(f"temperature sweep on {len(puzzles)} validation puzzles (mean groups found / won)")
    for t in TEMPERATURES:
        print(f"  T={t:<5}" + "".join(
            f"  {pl} {np.mean([r['groups_found'] for r in rs[t, pl]]):.3f} / {np.mean([r['won'] for r in rs[t, pl]]):.3f}"
            for pl in ["static", "feedback"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", default="numberbatch")
    parser.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--scoring", default="similarity", choices=["similarity", "nn"])
    args = parser.parse_args()

    splits = dict(zip(["train", "val", "test"], date_split(load_puzzles())))
    wv = get_embedding(args.embedding)

    # Load the trained scorer only when NN scoring is selected.
    model = None
    if args.scoring == "nn":
        checkpoint = torch.load(
            CHECKPOINTS[args.embedding], map_location="cpu", weights_only=True
        )
        if checkpoint["embedding"] != args.embedding:
            raise ValueError("Checkpoint embedding does not match.")
        if checkpoint.get("architecture", "features") != "features":
            raise ValueError("Expected a feature-based NN checkpoint.")
        model = GroupScorer(checkpoint["input_dim"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

    if args.sweep:
        sweep(splits["val"], wv, model)
        return

    names = list(splits) if args.split == "all" else [args.split]
    puzzles = [p for s in names for p in splits[s]]
    split_of = [s for s in names for _ in splits[s]]

    results = {s: [] for s, _ in PLAYERS}
    for p in puzzles:
        scores = score_puzzle(p["words"], wv, model)
        # shared by the static and feedback players
        totals = board_totals(scores)
        for s, _ in PLAYERS:
            results[s].append(run(scores, p["groups"], s, args.temperature, totals))

    n = len(puzzles)
    arr = {s: {m: np.array([r[m] for r in rs], dtype=float) for m in METRICS} for s, rs in results.items()}
    print(f"{args.embedding}, {args.scoring}, T={args.temperature}, {n} puzzles ({args.split}: "
          f"{puzzles[0]['date']} to {puzzles[-1]['date']})\n")

    print("=== 1. mean [95% bootstrap CI] ===")
    for s, name in PLAYERS:
        print(f"  {name:<13} " + "  |  ".join(f"{m} {fmt(*bootstrap_ci(arr[s][m]))}" for m in METRICS))

    print("\n=== 2. paired test: feedback - no feedback, same puzzles ===")
    for m in METRICS:
        mean, lo, hi, pb, pw = paired_test(arr["static"][m], arr["feedback"][m])
        print(f"  {m:<13} {fmt(mean, lo, hi, '+')}  p_boot {pb:.4f}  p_wilcoxon {pw:.2g}")
    d = arr["feedback"]["groups_found"] - arr["static"]["groups_found"]
    print(f"  groups_found: feedback better on {(d > 0).sum()}, worse on {(d < 0).sum()}, same on {(d == 0).sum()} puzzles")
    a, b = arr["static"]["won"].astype(bool), arr["feedback"]["won"].astype(bool)
    print(f"  won by both {(a & b).sum()}, feedback only {(b & ~a).sum()}, "
          f"no-feedback only {(a & ~b).sum()}, neither {(~a & ~b).sum()}")

    print("\n=== 3. % of real groups found, by color ===")
    for lv in range(4):
        pct = {s: np.mean([r["found"][p["levels"].index(lv)] for r, p in zip(results[s], puzzles)]) * 100
               for s, _ in PLAYERS}
        print(f"  {COLORS[lv]:<7} greedy {pct['greedy']:5.1f}%  no feedback {pct['static']:5.1f}%  "
              f"feedback {pct['feedback']:5.1f}%  ({pct['feedback'] - pct['static']:+.1f})")

    print("\n=== 4. how the games go ===")
    for s, name in PLAYERS:
        h = [fb for r in results[s] for _, fb in r["history"]]
        first = np.mean([r["history"][0][1] == "correct" for r in results[s]]) * 100
        won = arr[s]["won"].astype(bool)
        in_won = f"{arr[s]['mistakes'][won].mean():.2f}" if won.any() else "n/a (no wins)"
        print(f"  {name:<13} guesses/game {len(h) / n:.2f}  correct {h.count('correct') / len(h) * 100:4.1f}%  "
              f"one away {h.count('one_away') / len(h) * 100:4.1f}%  wrong {h.count('wrong') / len(h) * 100:4.1f}%  |  "
              f"1st guess right {first:.1f}%  |  mistakes in won games {in_won}")
    left = np.array([r["boards_left"] for r in results["feedback"]])
    print(f"  feedback player, boards still possible when the game ends: median {np.median(left):,.0f}, "
          f"exactly 1 in {(left == 1).mean() * 100:.1f}% of games")

    if len(names) > 1:
        print("\n=== 5. by split (groups found: no feedback -> feedback, difference [95% CI], Wilcoxon p) ===")
        for s in names:
            mask = np.array(split_of) == s
            mean, lo, hi, _, pw = paired_test(arr["static"]["groups_found"][mask], arr["feedback"]["groups_found"][mask])
            print(f"  {s:<6} n={mask.sum():<4} {arr['static']['groups_found'][mask].mean():.2f} -> "
                  f"{arr['feedback']['groups_found'][mask].mean():.2f}  ({fmt(mean, lo, hi, '+')})  p {pw:.2g}  |  "
                  f"won {arr['static']['won'][mask].mean() * 100:.0f}% -> {arr['feedback']['won'][mask].mean() * 100:.0f}%")

    #per-puzzle results, for plots and error analysis
    os.makedirs("results", exist_ok=True)
    # Separate files for each scoring method and temperature.
    path = f"results/h3_{args.embedding}_{args.scoring}_{args.split}_T{args.temperature:g}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "split"] + [f"{s}_{m}" for s, _ in PLAYERS for m in METRICS])
        for i, p in enumerate(puzzles):
            w.writerow([p["date"], split_of[i]] + [results[s][i][m] for s, _ in PLAYERS for m in METRICS])
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()