"""Compare plain similarity and a trained NN on validation puzzles."""

import argparse

import numpy as np
import torch

from src.data import date_split, load_puzzles
from src.embeddings import get_embedding
from src.evaluation.evaluate import count_correct_groups
from src.scoring.features import features_from_vectors
from src.scoring.model import GroupScorer
from src.solving.search import greedy_search
from src.solving.solvers import whole_board


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embedding",
        choices=["glove", "sbert", "numberbatch"],
        default="sbert",
    )
    parser.add_argument(
        "--search",
        choices=["greedy", "whole"],
        default="greedy",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional path to a feature-based NN checkpoint.",
    )
    args = parser.parse_args()

    if args.search == "greedy":
        solver = greedy_search
    else:
        solver = whole_board

    # Use an explicit path for variants such as the more-negatives model.
    checkpoint_path = (
        args.checkpoint or f"models/{args.embedding}_group_scorer.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # Older feature-based checkpoints don't have this field.
    architecture = checkpoint.get("architecture", "features")
    if architecture != "features":
        parser.error("This comparison expects a feature-based NN.")

    if checkpoint["embedding"] != args.embedding:
        parser.error("The checkpoint embedding must match --embedding.")

    # Rebuild the same architecture, restore its weights, and disable dropout.
    model = GroupScorer(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    embedding = get_embedding(checkpoint["embedding"])
    # This script never evaluates the held-out test split.
    _, validation_puzzles, _ = date_split(load_puzzles())

    results = {
        "Plain similarity": [],
        "Trained NN": [],
    }

    with torch.no_grad():
        for puzzle in validation_puzzles:
            vectors = embedding.vectors(puzzle["words"])
            features = features_from_vectors(vectors)

            # Plain scoring averages the six word-pair similarities.
            plain_scores = features[:, -6:].mean(axis=1)

            # The trained NN uses the full feature row.
            inputs = torch.from_numpy(features)
            nn_scores = model(inputs).cpu().numpy()

            # Both scorers use the same search method.
            for name, scores in [
                ("Plain similarity", plain_scores),
                ("Trained NN", nn_scores),
            ]:
                predictions = solver(scores)
                correct = count_correct_groups(
                    predictions,
                    puzzle["groups"],
                )
                results[name].append(correct)

    print(f"\nValidation puzzles: {len(validation_puzzles)}")
    print(f"Embedding: {args.embedding}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Saved NN epoch: {checkpoint['epoch']}")
    print(f"Search method: {args.search}\n")

    for name, counts in results.items():
        solved = sum(count == 4 for count in counts)

        print(name)
        print(f"  Average correct groups: {np.mean(counts):.3f}/4")
        print(f"  Fully solved: {solved}/{len(counts)}")


if __name__ == "__main__":
    main()
