"""Streamlit interface for solving puzzles and viewing experiment results."""

from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.data import load_puzzles
from src.embeddings import get_embedding
from src.evaluation.evaluate import count_correct_groups
from src.scoring.features import features_from_vectors
from src.scoring.model import GroupScorer
from src.solving.search import greedy_search
from src.solving.solvers import whole_board


# Resolve local files from the project folder, not the browser or terminal.
ROOT = Path(__file__).resolve().parents[2]

EMBEDDINGS = {
    "glove": "GloVe",
    "sbert": "Sentence-BERT",
    "numberbatch": "Numberbatch",
}

CHECKPOINTS = {
    "glove": ROOT / "models/glove_group_scorer.pt",
    "sbert": ROOT / "models/sbert_group_scorer.pt",
    "numberbatch": (
        ROOT / "models/numberbatch_group_scorer_more_negatives.pt"
    ),
}


@st.cache_data
def get_puzzles():
    return load_puzzles()


@st.cache_resource
def get_vectors(name):
    # Numberbatch uses the local vector file.
    if name == "numberbatch":
        from src.embeddings import Numberbatch

        return Numberbatch(
            path=str(ROOT / "data/numberbatch-en-19.08.txt.gz"),
            cache=str(ROOT / "data/numberbatch.kv"),
        )

    return get_embedding(name)


@st.cache_resource
def get_model(name, modified_time):
    # Include the file time in the cache key so replaced weights are reloaded.
    checkpoint = torch.load(
        CHECKPOINTS[name],
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["embedding"] != name:
        raise ValueError("Checkpoint embedding does not match the selection.")

    if checkpoint.get("architecture", "features") != "features":
        raise ValueError("Expected a feature-based NN checkpoint.")

    model = GroupScorer(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def solve_puzzle(puzzle, embedding_name, scoring, search):
    """Score the board words and select groups; answers are not used here."""
    embedding = get_vectors(embedding_name)
    vectors = embedding.vectors(puzzle["words"])
    # Both scoring methods start with the same vectors.
    features = features_from_vectors(vectors)

    if scoring == "Plain similarity":
        scores = features[:, -6:].mean(axis=1)
    else:
        path = CHECKPOINTS[embedding_name]
        model = get_model(embedding_name, path.stat().st_mtime_ns)

        with torch.no_grad():
            scores = model(torch.from_numpy(features)).cpu().numpy()

    if search == "Greedy":
        return greedy_search(scores)

    return whole_board(scores)


def show_predictions(puzzle, predictions):
    """Compare the completed prediction with the stored answers."""
    correct = count_correct_groups(predictions, puzzle["groups"])
    st.metric("Exact group matches", f"{correct}/4")

    st.subheader("Predicted groups")

    for number, group in enumerate(predictions, start=1):
        words = [puzzle["words"][i] for i in sorted(group)]
        text = f"Group {number}: {', '.join(words)}"

        if group in puzzle["groups"]:
            st.success(text)
        else:
            st.warning(text)

    with st.expander("Show correct answers"):
        for name, group in zip(
            puzzle["group_names"], puzzle["groups"]
        ):
            words = [puzzle["words"][i] for i in sorted(group)]
            st.write(f"**{name}:** {', '.join(words)}")


def show_solver():
    """Puzzle selection, solver settings, and the current prediction."""
    puzzles = get_puzzles()

    if not puzzles:
        st.error("No complete puzzles were loaded.")
        return

    puzzle_index = st.selectbox(
        "Choose a puzzle",
        options=range(len(puzzles)),
        format_func=lambda i: (
            f"Puzzle {puzzles[i]['id']} — {puzzles[i]['date']}"
        ),
    )
    puzzle = puzzles[puzzle_index]

    left, middle, right = st.columns(3)

    with left:
        embedding_name = st.selectbox(
            "Embedding",
            options=list(EMBEDDINGS),
            format_func=lambda name: EMBEDDINGS[name],
        )

    with middle:
        scoring = st.selectbox(
            "Scoring",
            ["Plain similarity", "Trained NN"],
        )

    with right:
        search = st.selectbox(
            "Search",
            ["Greedy", "Whole-board"],
        )

    st.subheader(f"Puzzle — {puzzle['date']}")

    for row in range(4):
        columns = st.columns(4)

        for column in range(4):
            index = row * 4 + column
            columns[column].info(puzzle["words"][index])

    # Hide stale results when the user changes the puzzle or solver settings.
    selection = (puzzle["id"], embedding_name, scoring, search)

    if st.button("Run solver", type="primary"):
        with st.spinner("Loading models and solving..."):
            try:
                predictions = solve_puzzle(
                    puzzle, embedding_name, scoring, search
                )
                st.session_state["solution"] = {
                    "selection": selection,
                    "predictions": predictions,
                }
            except Exception as error:
                st.session_state.pop("solution", None)
                st.error(f"Could not solve the puzzle: {error}")

    solution = st.session_state.get("solution")

    if solution and solution["selection"] == selection:
        show_predictions(puzzle, solution["predictions"])

    st.caption(
        "Predictions use only the words. "
        "Correct answers are used afterward for evaluation."
    )


def show_results():
    """Read existing test tables instead of rerunning experiments in the app."""
    st.subheader("Held-out test results")
    st.write(
        "All 12 configurations were evaluated on the same 95 test puzzles. "
        "These tables read saved results; they do not rerun experiments."
    )

    summary_path = ROOT / "results/test_summary.csv"

    if summary_path.exists():
        summary = pd.read_csv(summary_path)

        st.dataframe(
            summary,
            hide_index=True,
            column_config={
                "average_correct_groups": st.column_config.NumberColumn(
                    "Average correct groups /4",
                    format="%.3f",
                ),
                "solve_rate": st.column_config.NumberColumn(
                    "Solve rate (0–1)",
                    format="%.3f",
                ),
            },
        )
    else:
        st.info("The saved test summary was not found.")

    with st.expander("Paired comparisons and confidence intervals"):
        comparison_path = ROOT / "results/test_comparisons.csv"

        if comparison_path.exists():
            st.dataframe(
                pd.read_csv(comparison_path),
                hide_index=True,
            )
            st.caption(
                "Positive differences favor NN scoring or whole-board search. "
                "Correct-group differences are groups per puzzle. "
                "Fully-solved differences are proportions: 0.05 means "
                "5 percentage points. Intervals are exploratory and "
                "not adjusted for multiple comparisons."
            )
        else:
            st.info("The saved comparison results were not found.")


st.set_page_config(page_title="Connections AI Solver", layout="wide")
st.title("Connections AI Solver")

solver_tab, results_tab = st.tabs(["Puzzle Solver", "Experiment Results"])

with solver_tab:
    show_solver()

with results_tab:
    show_results()
