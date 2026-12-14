"""Evaluate frozen scoring methods on the held-out test puzzles."""

import csv
from pathlib import Path

import numpy as np
import torch

from src.data import date_split, load_puzzles
from src.embeddings import get_embedding
from src.evaluation.evaluate import count_correct_groups
from src.scoring.features import features_from_vectors
from src.scoring.model import GroupScorer
from src.solving.search import greedy_search
from src.solving.solvers import whole_board


# Feature-based models trained with 4 correct + 4 incorrect groups per puzzle.
# The original Numberbatch model was selected by validation before initial testing.
# Its controlled test comparison was added after the initial results were reviewed.
CHECKPOINTS = {
    "glove": "models/glove_group_scorer.pt",
    "sbert": "models/sbert_group_scorer.pt",
    "numberbatch": "models/numberbatch_group_scorer_original.pt",
}

SOLVERS = {
    "greedy": greedy_search,
    "whole": whole_board,
}


def save_csv(path, rows):
    """Write a table using the first row's keys as column names."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    summary_path = output_dir / "test_summary.csv"
    details_path = output_dir / "test_per_puzzle.csv"

    # Avoid accidentally replacing a previous final evaluation.
    if summary_path.exists() or details_path.exists():
        raise FileExistsError("Test results already exist. Keep them for review.")

    for path in CHECKPOINTS.values():
        if not Path(path).exists():
            raise FileNotFoundError(path)

    _, _, test_puzzles = date_split(load_puzzles())

    print(f"Test puzzles: {len(test_puzzles)}")
    print(
        f"Dates: {test_puzzles[0]['date']} "
        f"to {test_puzzles[-1]['date']}"
    )

    summary_rows = []
    detail_rows = []

    for name, checkpoint_path in CHECKPOINTS.items():
        print(f"\nLoading {name}...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["embedding"] != name:
            raise ValueError(f"Wrong embedding in {checkpoint_path}")

        if checkpoint.get("architecture", "features") != "features":
            raise ValueError("Expected a feature-based NN checkpoint.")

        # Restore the selected NN; testing never changes its weights.
        model = GroupScorer(checkpoint["input_dim"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        embedding = get_embedding(name)

        # Keep separate results for each scoring/search combination.
        counts = {
            (scoring, search): []
            for scoring in ["similarity", "nn"]
            for search in SOLVERS
        }

        with torch.no_grad():
            for index, puzzle in enumerate(test_puzzles, start=1):
                vectors = embedding.vectors(puzzle["words"])
                features = features_from_vectors(vectors)

                # Both scoring methods use the same word vectors.
                scores_by_method = {
                    "similarity": features[:, -6:].mean(axis=1),
                    "nn": model(
                        torch.from_numpy(features)
                    ).cpu().numpy(),
                }

                # Give the same scores to both solvers on the same board.
                for scoring, scores in scores_by_method.items():
                    for search, solver in SOLVERS.items():
                        predictions = solver(scores)
                        correct = count_correct_groups(
                            predictions, puzzle["groups"]
                        )

                        counts[(scoring, search)].append(correct)

                        # Keep puzzle IDs so later comparisons can be paired.
                        detail_rows.append({
                            "puzzle_id": puzzle["id"],
                            "date": puzzle["date"],
                            "embedding": name,
                            "scoring": scoring,
                            "search": search,
                            "correct_groups": correct,
                            "fully_solved": int(correct == 4),
                            "checkpoint": (
                                checkpoint_path if scoring == "nn" else ""
                            ),
                        })

                if index % 10 == 0 or index == len(test_puzzles):
                    print(f"  Evaluated {index}/{len(test_puzzles)}")

        for (scoring, search), values in counts.items():
            solved = sum(value == 4 for value in values)

            row = {
                "embedding": name,
                "scoring": scoring,
                "search": search,
                "puzzles": len(values),
                "average_correct_groups": float(np.mean(values)),
                "fully_solved": solved,
                "solve_rate": solved / len(values),
            }
            summary_rows.append(row)

            print(
                f"  {scoring}, {search}: "
                f"{row['average_correct_groups']:.3f}/4, "
                f"{solved}/{len(values)} fully solved"
            )

        del model, embedding

    # Write only after every method finishes; keep the recorded results.
    save_csv(details_path, detail_rows)
    save_csv(summary_path, summary_rows)

    print(f"\nSaved {summary_path}")
    print(f"Saved {details_path}")


if __name__ == "__main__":
    main()
