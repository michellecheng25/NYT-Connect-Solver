"""Train either NN and keep the best model on validation puzzles."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from src.data import date_split, load_puzzles
from src.embeddings import get_embedding
from src.evaluation.evaluate import count_correct_groups
from src.scoring.features import features_from_vectors
from src.scoring.model import GroupScorer
from src.scoring.set_features import candidate_vectors
from src.scoring.set_model import SetGroupScorer
from src.solving.search import greedy_search
from src.training.training_data import (
    group_labels,
    sample_training_candidates,
)


# Keep these fixed when comparing the sampling methods.
SEED = 42
LEARNING_RATE = 0.0003
MAX_EPOCHS = 30
PATIENCE = 5


def prepare_vectors(puzzles, embedding):
    """Keep word vectors in memory instead of encoding every epoch."""
    prepared = []

    for index, puzzle in enumerate(puzzles, start=1):
        vectors = np.asarray(
            embedding.vectors(puzzle["words"]),
            dtype=np.float32,
        )
        prepared.append({
            "puzzle": puzzle,
            "vectors": vectors,
        })

        if index % 50 == 0 or index == len(puzzles):
            print(f"Encoded {index}/{len(puzzles)} puzzles")

    return prepared


def train_one_epoch(
    model,
    train_data,
    optimizer,
    loss_fn,
    rng,
    prepare_inputs=features_from_vectors,
    n_hard=2,
    n_other=2,
):
    """Train on one sampled batch from each puzzle."""
    model.train()
    total_loss = 0.0
    total_examples = 0

    for index in rng.permutation(len(train_data)):
        item = train_data[index]
        puzzle = item["puzzle"]

        # Use the same candidate positions for inputs and answer labels.
        selected = sample_training_candidates(
            puzzle,
            rng,
            n_hard=n_hard,
            n_other=n_other,
        )

        features = prepare_inputs(item["vectors"], selected)
        labels = group_labels(puzzle)[selected]

        inputs = torch.from_numpy(features)
        targets = torch.from_numpy(labels)

        # Clear the previous batch, then update the scoring network.
        optimizer.zero_grad()
        scores = model(inputs)
        loss = loss_fn(scores, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(selected)
        total_examples += len(selected)

    return total_loss / total_examples


def evaluate_validation(
    model,
    val_data,
    prepare_inputs=features_from_vectors,
):
    """Evaluate all candidates using greedy search, without training."""
    # Disable dropout. Validation never updates weights.
    model.eval()
    total_correct = 0
    fully_solved = 0

    with torch.no_grad():
        for item in val_data:
            # Check all 1,820 groups, not just the training sample.
            features = prepare_inputs(item["vectors"])
            scores = model(torch.from_numpy(features)).cpu().numpy()

            predictions = greedy_search(scores)
            correct = count_correct_groups(
                predictions,
                item["puzzle"]["groups"],
            )

            total_correct += correct
            fully_solved += int(correct == 4)

    count = len(val_data)
    return {
        "average_groups": total_correct / count,
        "solve_rate": fully_solved / count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embedding",
        choices=["glove", "sbert", "numberbatch"],
        default="sbert",
    )
    parser.add_argument(
        "--architecture",
        choices=["features", "set"],
        default="features",
    )
    parser.add_argument(
        "--more-negatives",
        action="store_true",
        help="Train with 8 hard and 8 other negatives per puzzle.",
    )
    args = parser.parse_args()

    # The larger-sample experiment was run only with the feature-based NN.
    if args.more_negatives and args.architecture != "features":
        parser.error("--more-negatives currently requires --architecture features")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    train_puzzles, val_puzzles, test_puzzles = date_split(load_puzzles())
    embedding = get_embedding(args.embedding)

    embedding_models = {
        "glove": "glove-wiki-gigaword-100",
        "sbert": "sentence-transformers/all-MiniLM-L6-v2",
        "numberbatch": "numberbatch-en-19.08",
    }

    # Each architecture needs its own inputs and checkpoint filename.
    if args.architecture == "set":
        input_dim = embedding.dim
        model = SetGroupScorer(embedding_dim=input_dim)
        prepare_inputs = candidate_vectors
        filename = f"{args.embedding}_set_scorer"
    else:
        input_dim = 2 * embedding.dim + 6
        model = GroupScorer(input_dim=input_dim)
        prepare_inputs = features_from_vectors
        filename = f"{args.embedding}_group_scorer"

    model = model.to("cpu")

    # Always include four correct groups; choose how many wrong groups to add.
    n_hard = 8 if args.more_negatives else 2
    n_other = 8 if args.more_negatives else 2

    if args.more_negatives:
        filename += "_more_negatives"

    model_path = Path("models") / f"{filename}.pt"
    model_path.parent.mkdir(exist_ok=True)

    # Give four positives the same total weight as the sampled negatives.
    positive_weight = (n_hard + n_other) / 4
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, dtype=torch.float32)
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Training puzzles: {len(train_puzzles)}")
    print(f"Validation puzzles: {len(val_puzzles)}")
    print(f"Test puzzles reserved: {len(test_puzzles)}")
    print(f"Architecture: {args.architecture}")
    print(f"Input dimension: {input_dim}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Groups per puzzle: 4 correct + {n_hard} hard + {n_other} other")
    print(f"Positive loss weight: {positive_weight}")
    print(f"Checkpoint: {model_path}")

    # Only prepare train and validation data. Keep the test split reserved.
    print("\nPreparing training vectors...")
    train_data = prepare_vectors(train_puzzles, embedding)

    print("\nPreparing validation vectors...")
    val_data = prepare_vectors(val_puzzles, embedding)

    best_average = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        training_loss = train_one_epoch(
            model,
            train_data,
            optimizer,
            loss_fn,
            rng,
            prepare_inputs=prepare_inputs,
            n_hard=n_hard,
            n_other=n_other,
        )

        validation = evaluate_validation(
            model,
            val_data,
            prepare_inputs=prepare_inputs,
        )
        average = validation["average_groups"]

        print(
            f"Epoch {epoch:02d} | "
            f"Loss: {training_loss:.4f} | "
            f"Validation groups: {average:.3f}/4 | "
            f"Fully solved: {validation['solve_rate']:.1%}"
        )

        # Select by greedy validation groups; ties keep the earlier epoch.
        if average > best_average:
            best_average = average
            epochs_without_improvement = 0

            # Save settings with the weights so we can identify each experiment.
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": args.architecture,
                    "input_dim": input_dim,
                    "embedding": args.embedding,
                    "embedding_model": embedding_models[args.embedding],
                    "learning_rate": LEARNING_RATE,
                    "seed": SEED,
                    "n_hard": n_hard,
                    "n_other": n_other,
                    "positive_weight": positive_weight,
                    "epoch": epoch,
                    "validation_average_groups": average,
                    "validation_solve_rate": validation["solve_rate"],
                    "selection_search": "greedy",
                },
                model_path,
            )
            print(f"  Saved best model to {model_path}")
        else:
            epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:
                print(f"Stopping: no improvement for {PATIENCE} epochs.")
                break

    print(f"\nBest validation average: {best_average:.3f}/4")


if __name__ == "__main__":
    main()
