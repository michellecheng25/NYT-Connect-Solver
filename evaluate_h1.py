"""
Hypothesis 1 on the TEST set: does training beat plain similarity?

    python evaluate_h1.py

For each embedding, compares plain similarity against the trained models from
train.py (hw=3 and hw=1, averaged over seeds) on the 95 test puzzles:
  1. ranking metrics and greedy-game results with 95% bootstrap confidence intervals
  2. paired tests (trained vs. plain on the same puzzles)
  3. results by difficulty color
  4. results by group type, if experiments/group_types.csv has been tagged

Also writes results/h1_test_groups.csv: every test group with its rank under each scorer.
"""
import csv
import glob
import os
import numpy as np
import torch
from scipy.stats import wilcoxon
from src.data import load_puzzles, date_split
from src.features import load_features
from src.model import load_scorer
from src.solvers import play
from train import plain_scores, predict
from by_difficulty import group_ranks, COLORS

EMBEDDINGS = ["glove", "numberbatch", "sbert"]
METRICS = ["top1", "top10", "avg_rank", "groups_found", "won"]
B = 10000  # bootstrap resamples
rng = np.random.default_rng(0)


def puzzle_metrics(scores, puzzles):
    """per-puzzle metrics (each an array with one value per puzzle) plus every group's rank"""
    ranks, _ = group_ranks(scores, puzzles)
    ranks = ranks.reshape(len(puzzles), 4)
    games = [play(s, p["groups"], use_one_away=False) for s, p in zip(scores, puzzles)]
    return {
        "top1": (ranks.min(axis=1) == 1).astype(float),
        "top10": (ranks <= 10).sum(axis=1).astype(float),
        "avg_rank": ranks.mean(axis=1),
        "groups_found": np.array([g["groups_found"] for g in games], dtype=float),
        "won": np.array([g["won"] for g in games], dtype=float),
        "ranks": ranks,
    }


def bootstrap_ci(x):
    """mean and 95% confidence interval, resampling puzzles with replacement"""
    idx = rng.integers(0, len(x), (B, len(x)))
    means = x[idx].mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def paired_test(plain, trained):
    """
    trained - plain on the same puzzles.
    returns mean difference, its 95% bootstrap CI, bootstrap p-value, and Wilcoxon p-value.
    """
    d = trained - plain
    mean, lo, hi = bootstrap_ci(d)
    idx = rng.integers(0, len(d), (B, len(d)))
    means = d[idx].mean(axis=1)
    p_boot = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    p_wil = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return mean, lo, hi, p_boot, p_wil


def trained_metrics(X, puzzles, embedding, hw):
    """metrics for each seed's model, and the per-puzzle average over seeds"""
    paths = sorted(glob.glob(f"results/{embedding}_hw{hw}_seed*.pt"))
    per_seed = [puzzle_metrics(predict(load_scorer(p), torch.tensor(X)), puzzles) for p in paths]
    avg = {m: np.mean([s[m] for s in per_seed], axis=0) for m in METRICS + ["ranks"]}
    return per_seed, avg


def top10_share(per_seed, mask):
    """for each selected group, the fraction of seeds that put it in the top 10"""
    return np.mean([s["ranks"][mask] <= 10 for s in per_seed], axis=0)


def fmt(mean, lo, hi, digits=2):
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def main():
    puzzles = load_puzzles()
    _, _, test = date_split(np.arange(len(puzzles)))
    test_puzzles = [puzzles[i] for i in test]
    print(f"{len(test_puzzles)} test puzzles ({test_puzzles[0]['date']} to {test_puzzles[-1]['date']})\n")

    plain, trained = {}, {}
    for emb in EMBEDDINGS:
        X, _ = load_features(puzzles, emb)
        plain[emb] = puzzle_metrics(plain_scores(X[test]), test_puzzles)
        for hw in (3, 1):
            trained[emb, hw] = trained_metrics(X[test], test_puzzles, emb, hw)

    # 1. results with confidence intervals
    print("=== 1. test results: mean [95% bootstrap CI]; trained = average over 5 seeds (± seed spread) ===")
    for emb in EMBEDDINGS:
        print(f"\n{emb}")
        for name, m, seeds in [("plain", plain[emb], None),
                               ("trained hw=3", trained[emb, 3][1], trained[emb, 3][0]),
                               ("trained hw=1", trained[emb, 1][1], trained[emb, 1][0])]:
            row = []
            for k in METRICS:
                digits = 0 if k == "avg_rank" else 2
                cell = fmt(*bootstrap_ci(m[k]), digits)
                if seeds:
                    cell += f" ±{np.std([s[k].mean() for s in seeds]):.{digits}f}"
                row.append(f"{k} {cell}")
            print(f"  {name:<13} " + "  |  ".join(row))

    # 2. paired tests
    print("\n=== 2. paired tests: trained (hw=3) - plain, same 95 puzzles ===")
    print("metric: mean difference [95% CI], bootstrap p, Wilcoxon p   (avg_rank: negative = better)")
    for emb in EMBEDDINGS:
        print(f"\n{emb}")
        for k in METRICS:
            mean, lo, hi, pb, pw = paired_test(plain[emb][k], trained[emb, 3][1][k])
            digits = 0 if k == "avg_rank" else 3
            print(f"  {k:<13} {fmt(mean, lo, hi, digits):<26} p_boot {pb:.3f}  p_wilcoxon {pw:.3f}")
    print("\nhard weight 3 vs 1 (trained hw=3 - trained hw=1):")
    for emb in EMBEDDINGS:
        mean, lo, hi, pb, pw = paired_test(trained[emb, 1][1]["top10"], trained[emb, 3][1]["top10"])
        print(f"  {emb:<12} top10 {fmt(mean, lo, hi, 3):<26} p_boot {pb:.3f}  p_wilcoxon {pw:.3f}")

    # 3. by color (group level: 95 groups per color)
    levels = np.array([p["levels"] for p in test_puzzles])
    print("\n=== 3. by difficulty color (test, 95 groups per color) ===")
    print("avg rank: plain -> trained (gain [95% CI]) | % in top 10: plain -> trained (gain [95% CI])")
    for emb in EMBEDDINGS:
        print(f"\n{emb}")
        for lv in range(4):
            mask = levels == lv
            pr, tr = plain[emb]["ranks"][mask], trained[emb, 3][1]["ranks"][mask]
            t_in = top10_share(trained[emb, 3][0], mask)
            g_rank = bootstrap_ci(pr - tr)
            g_top = bootstrap_ci(100 * (t_in - (pr <= 10)))
            print(f"  {COLORS[lv]:<7} rank {pr.mean():4.0f} -> {tr.mean():4.0f} (gain {fmt(*g_rank, 0)})  |  "
                  f"top10 {(pr <= 10).mean() * 100:5.1f}% -> {t_in.mean() * 100:5.1f}% (gain {fmt(*g_top, 1)})")

    # export every test group for tagging and per-type analysis
    os.makedirs("results", exist_ok=True)
    with open("results/h1_test_groups.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "group_name", "level", "words"]
                   + [f"rank_plain_{e}" for e in EMBEDDINGS] + [f"rank_trained_{e}" for e in EMBEDDINGS])
        for i, p in enumerate(test_puzzles):
            for j, (name, group) in enumerate(zip(p["group_names"], p["groups"])):
                words = " / ".join(p["words"][k] for k in sorted(group))
                w.writerow([p["date"], name, p["levels"][j], words]
                           + [int(plain[e]["ranks"][i, j]) for e in EMBEDDINGS]
                           + [round(float(trained[e, 3][1]["ranks"][i, j]), 1) for e in EMBEDDINGS])
    print("\nwrote results/h1_test_groups.csv")

    # 4. by group type (only if tagged)
    tags_path = "experiments/group_types.csv"
    if not os.path.exists(tags_path):
        return
    with open(tags_path) as f:
        tags = {(r["date"], r["group_name"]): r["type"] for r in csv.DictReader(f) if r["type"]}
    keys = [(p["date"], name) for p in test_puzzles for name in p["group_names"]]
    types = np.array([tags.get(k, "") for k in keys]).reshape(len(test_puzzles), 4)
    tagged = types != ""
    print(f"\n=== 4. by group type ({tagged.sum()} tagged test groups) ===")
    print("% of groups the scorer puts in its top 10 (and avg rank); a 'failure' = not in top 10")
    for t in sorted(set(types[tagged])):
        mask = types == t
        cells = []
        for e in EMBEDDINGS:
            pr = plain[e]["ranks"][mask]
            cells.append(f"{e} plain {(pr <= 10).mean() * 100:5.1f}% ({pr.mean():4.0f})")
        tr = trained["glove", 3][1]["ranks"][mask]
        t_in = top10_share(trained["glove", 3][0], mask)
        cells.append(f"glove trained {t_in.mean() * 100:5.1f}% ({tr.mean():4.0f})")
        print(f"  {t:<12} n={mask.sum():<3} " + "  |  ".join(cells))


if __name__ == "__main__":
    main()
