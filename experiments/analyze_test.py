"""Compare methods using the saved test results."""

import csv
from pathlib import Path

import numpy as np


def confidence_interval(differences, rng):
    """Bootstrap matched puzzle differences, keeping the pairing intact."""
    differences = np.asarray(differences, dtype=float)

    # Resample puzzles, not individual predictions from different methods.
    samples = rng.choice(
        differences,
        size=(10000, len(differences)),
        replace=True,
    )

    # Each row is a new sample of puzzles; take its average difference.
    averages = samples.mean(axis=1)
    lower, upper = np.percentile(averages, [2.5, 97.5])

    # The point estimate still comes from the original 95 puzzles.
    return differences.mean(), lower, upper


def main():
    results = {}

    # Collect each method's correct-group count for each puzzle.
    with open("results/test_per_puzzle.csv", newline="") as file:
        for row in csv.DictReader(file):
            method = (
                row["embedding"],
                row["scoring"],
                row["search"],
            )
            puzzle_id = row["puzzle_id"]
            results.setdefault(method, {})

            if puzzle_id in results[method]:
                raise ValueError("Duplicate result for a method and puzzle.")

            results[method][puzzle_id] = int(row["correct_groups"])

    comparisons = []

    # Compare scoring methods while keeping search the same.
    for embedding in ["glove", "sbert", "numberbatch"]:
        for search in ["greedy", "whole"]:
            comparisons.append((
                f"{embedding}, {search}: NN minus similarity",
                (embedding, "similarity", search),
                (embedding, "nn", search),
            ))

    # Compare search methods while keeping scoring the same.
    for embedding in ["glove", "sbert", "numberbatch"]:
        for scoring in ["similarity", "nn"]:
            comparisons.append((
                f"{embedding}, {scoring}: whole minus greedy",
                (embedding, scoring, "greedy"),
                (embedding, scoring, "whole"),
            ))

    rng = np.random.default_rng(42)
    output = []

    for label, method_a, method_b in comparisons:
        a = results[method_a]
        b = results[method_b]

        if set(a) != set(b):
            raise ValueError("Methods must use the same test puzzles.")

        # Align by ID so both methods refer to exactly the same puzzle.
        puzzle_ids = sorted(a)

        for metric in ["correct_groups", "fully_solved"]:
            if metric == "correct_groups":
                differences = [
                    b[puzzle] - a[puzzle]
                    for puzzle in puzzle_ids
                ]
            else:
                # 1 means fully solved. Differences are proportions, not percent.
                differences = [
                    int(b[puzzle] == 4) - int(a[puzzle] == 4)
                    for puzzle in puzzle_ids
                ]

            mean, lower, upper = confidence_interval(differences, rng)

            output.append({
                "comparison": label,
                "metric": metric,
                "puzzles": len(puzzle_ids),
                "mean_difference": mean,
                "ci_lower": lower,
                "ci_upper": upper,
            })

            print(
                f"{label} | {metric}: "
                f"{mean:+.3f}, "
                f"95% CI [{lower:+.3f}, {upper:+.3f}]"
            )

    path = Path("results/test_comparisons.csv")

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    print(f"\nSaved {path}")
    print(
        "These are exploratory intervals, "
        "not adjusted for multiple comparisons."
    )


if __name__ == "__main__":
    main()
