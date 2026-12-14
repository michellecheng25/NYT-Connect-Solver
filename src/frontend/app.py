"""Streamlit demo for the Connections solver."""

from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.data import load_puzzles
from src.embeddings import get_embedding, Numberbatch
from src.evaluation.evaluate import count_correct_groups
from src.scoring.features import features_from_vectors
from src.scoring.model import GroupScorer
from src.solving.search import greedy_search
from src.solving.solvers import BoardPlayer, get_feedback, whole_board


# Find models and results relative to the project, not the terminal folder.
ROOT = Path(__file__).resolve().parents[2]

EMBEDDINGS = {
    "glove": "GloVe",
    "sbert": "Sentence-BERT",
    "numberbatch": "Numberbatch",
}

# These are the selected feature-based NNs, including the Numberbatch variant.
CHECKPOINTS = {
    "glove": ROOT / "models/glove_group_scorer.pt",
    "sbert": ROOT / "models/sbert_group_scorer.pt",
    "numberbatch": ROOT / "models/numberbatch_group_scorer_more_negatives.pt",
}

# Selected using validation puzzles, before feedback testing.
TEMPERATURES = {
    ("glove", "Plain similarity"): 0.05,
    ("glove", "Trained NN"): 0.2,
    ("sbert", "Plain similarity"): 0.05,
    ("sbert", "Trained NN"): 0.2,
    ("numberbatch", "Plain similarity"): 0.02,
    ("numberbatch", "Trained NN"): 0.2,
}


@st.cache_data
def get_puzzles():
    """Load the dataset once instead of reloading it on every button click."""
    return load_puzzles()


@st.cache_resource
def get_vectors(name):
    """Keep pretrained embeddings loaded between page reruns."""
    if name == "numberbatch":
        return Numberbatch(
            path=str(ROOT / "data/numberbatch-en-19.08.txt.gz"),
            cache=str(ROOT / "data/numberbatch.kv"),
        )

    return get_embedding(name)


@st.cache_resource
def get_model(name, modified_time):
    # modified_time is a cache key: replacing the file reloads the model.
    checkpoint = torch.load(
        CHECKPOINTS[name],
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["embedding"] != name:
        raise ValueError("Checkpoint embedding does not match.")

    if checkpoint.get("architecture", "features") != "features":
        raise ValueError("Expected a feature-based NN checkpoint.")

    model = GroupScorer(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    # Turn off training dropout before using the saved scorer.
    model.eval()
    return model


def get_scores(words, embedding_name, scoring):
    """Use only the words to score all 1,820 candidate groups."""
    embedding = get_vectors(embedding_name)
    features = features_from_vectors(embedding.vectors(words))

    # The final six columns contain the word-pair cosine similarities.
    if scoring == "Plain similarity":
        return features[:, -6:].mean(axis=1)

    path = CHECKPOINTS[embedding_name]
    model = get_model(embedding_name, path.stat().st_mtime_ns)

    with torch.no_grad():
        return model(torch.from_numpy(features)).cpu().numpy()


def solve_words(words, embedding_name, scoring, search):
    """Use the same scores with either greedy or whole-board search."""
    scores = get_scores(words, embedding_name, scoring)

    if search == "Greedy":
        return greedy_search(scores)

    return whole_board(scores)


def group_text(words, group):
    """Convert a group's board positions back to readable words."""
    return ", ".join(words[i] for i in sorted(group))


def show_board(words):
    """Display four tiles per row, including partially solved boards."""
    for start in range(0, len(words), 4):
        columns = st.columns(4)

        for column, word in zip(columns, words[start:start + 4]):
            column.info(word)


def choose_puzzle(puzzles, key):
    index = st.selectbox(
        "Choose a puzzle",
        range(len(puzzles)),
        format_func=lambda i: (
            f"Puzzle {puzzles[i]['id']} — {puzzles[i]['date']}"
        ),
        key=key,
    )
    return puzzles[index]


def choose_scoring(prefix):
    """Use separate widget keys so one tab does not change another's settings."""
    left, right = st.columns(2)

    with left:
        embedding = st.selectbox(
            "Embedding",
            list(EMBEDDINGS),
            format_func=lambda name: EMBEDDINGS[name],
            key=f"{prefix}_embedding",
        )

    with right:
        scoring = st.selectbox(
            "Scoring",
            ["Plain similarity", "Trained NN"],
            key=f"{prefix}_scoring",
        )

    return embedding, scoring


def show_predictions(words, predictions, truth=None):
    # Only dataset puzzles have known answers to compare against.
    if truth is not None:
        correct = count_correct_groups(predictions, truth)
        st.metric("Exact group matches", f"{correct}/4")

    st.subheader("Predicted groups")

    for number, group in enumerate(predictions, start=1):
        text = f"Group {number}: {group_text(words, group)}"

        if truth is None:
            st.info(text)
        elif group in truth:
            st.success(text)
        else:
            st.warning(text)


def show_answers(puzzle):
    """Keep the true groups collapsed until the viewer opens them."""
    with st.expander("Show correct answers"):
        for name, group in zip(puzzle["group_names"], puzzle["groups"]):
            st.write(f"**{name}:** {group_text(puzzle['words'], group)}")


def show_solver(puzzles):
    st.write("Solve a dataset puzzle using the selected methods.")

    puzzle = choose_puzzle(puzzles, "solver_puzzle")
    embedding, scoring = choose_scoring("solver")
    search = st.selectbox(
        "Search",
        ["Greedy", "Whole-board"],
        key="solver_search",
    )

    st.subheader(f"Puzzle — {puzzle['date']}")
    show_board(puzzle["words"])

    # Store the settings with the result so old predictions can be hidden.
    selection = (puzzle["id"], embedding, scoring, search)

    if st.button("Run solver", type="primary", key="run_solver"):
        with st.spinner("Scoring groups and solving..."):
            try:
                predictions = solve_words(
                    puzzle["words"], embedding, scoring, search
                )
                st.session_state["solution"] = {
                    "selection": selection,
                    "predictions": predictions,
                }
            except Exception as error:
                st.session_state.pop("solution", None)
                st.error(f"Could not solve the puzzle: {error}")

    solution = st.session_state.get("solution")

    # Hide old predictions when the puzzle or settings change.
    if solution and solution["selection"] == selection:
        show_predictions(
            puzzle["words"],
            solution["predictions"],
            puzzle["groups"],
        )
        show_answers(puzzle)

    st.caption("Answers are used only after prediction to check accuracy.")


def show_custom_puzzle():
    st.write(
        "Enter 16 unique words or phrases, separated by commas or new lines."
    )

    text = st.text_area(
        "Your words",
        placeholder="Enter your 16 words here...",
        height=140,
        key="custom_words",
    )

    # Leave spaces inside phrases alone; split only on commas or new lines.
    words = [
        word.strip()
        for word in text.replace("\n", ",").split(",")
        if word.strip()
    ]

    st.caption(f"Entries: {len(words)}/16")

    embedding, scoring = choose_scoring("custom")
    mode = st.radio(
        "How to solve",
        ["Predict all groups", "Play with feedback"],
        key="custom_mode",
        horizontal=True,
    )

    if mode == "Play with feedback":
        show_custom_feedback(words, embedding, scoring)
        return

    search = st.selectbox(
        "Search",
        ["Greedy", "Whole-board"],
        key="custom_search",
    )

    selection = (tuple(words), embedding, scoring, search)

    if st.button("Solve custom puzzle", type="primary"):
        st.session_state.pop("custom_solution", None)

        if len(words) != 16:
            st.error("Enter exactly 16 words or phrases.")
        # Treat SNOW and snow as duplicates.
        elif len({word.casefold() for word in words}) != 16:
            st.error("Each entry must be unique.")
        else:
            with st.spinner("Scoring groups and solving..."):
                try:
                    predictions = solve_words(
                        words, embedding, scoring, search
                    )
                    st.session_state["custom_solution"] = {
                        "selection": selection,
                        "predictions": predictions,
                    }
                except Exception as error:
                    st.error(f"Could not solve the puzzle: {error}")

    solution = st.session_state.get("custom_solution")

    if solution and solution["selection"] == selection:
        show_board(words)
        show_predictions(words, solution["predictions"])

    st.caption(
        "Custom predictions are not checked for correctness because "
        "no answer groups are provided."
    )



def show_custom_feedback(words, embedding, scoring):
    """Let the viewer report game responses when no answer key is available."""
    st.write(
        "Check each suggested group in your puzzle, then report the response. "
        "Both One away and Wrong count as a mistake."
    )
    temperature = TEMPERATURES[(embedding, scoring)]
    st.caption(f"Guessing order: confident. Temperature: {temperature}.")
    selection = (tuple(words), embedding, scoring, temperature)
    game = st.session_state.get("custom_feedback_game")

    # A game belongs to these exact words and scoring settings.
    if game and game["selection"] != selection:
        st.session_state.pop("custom_feedback_game", None)
        game = None

    if st.button("Start / restart custom game", key="custom_game_start"):
        st.session_state.pop("custom_feedback_game", None)
        # A restarted game must not keep a response from an earlier guess.
        for key in list(st.session_state):
            if key.startswith("custom_response_"):
                del st.session_state[key]
        game = None

        if len(words) != 16:
            st.error("Enter exactly 16 words or phrases.")
        elif len({word.casefold() for word in words}) != 16:
            st.error("Each entry must be unique.")
        else:
            with st.spinner("Preparing the player..."):
                try:
                    scores = get_scores(words, embedding, scoring)
                    player = BoardPlayer(
                        scores, temperature=temperature, use_feedback=True
                    )
                    game = {
                        "selection": selection,
                        "player": player,
                        "guess": player.next_guess(),
                    }
                    st.session_state["custom_feedback_game"] = game
                except Exception as error:
                    st.error(f"Could not start the game: {error}")

    if game is None:
        st.info("Enter your words and start the game to get the first guess.")
        return

    player = game["player"]
    if not player.done() and len(player.boards) > 0:
        st.subheader("Suggested guess")
        st.info(group_text(words, game["guess"]))
        st.write("Click the response to get the next guess:")
        response = None
        turn = len(player.history)
        for column, label, value in zip(
            st.columns(3),
            ["Correct", "One away", "Wrong"],
            ["correct", "one_away", "wrong"],
        ):
            if column.button(label, key=f"custom_response_{turn}_{value}"):
                response = value

        if response is not None:
            feedback = response
            with st.spinner("Updating possible boards..."):
                player.give_feedback(game["guess"], feedback)
                # Conflicting responses can eliminate every possible board.
                game["guess"] = (
                    None if player.done() or len(player.boards) == 0
                    else player.next_guess()
                )
                st.session_state["custom_feedback_game"] = game
            st.rerun()

    left, right = st.columns(2)
    left.metric("Groups marked correct", f"{len(player.solved)}/4")
    right.metric("Mistakes", f"{player.mistakes}/4")

    if len(player.boards) == 0:
        st.error(
            "No board matches the responses entered. Check the words and "
            "responses, then restart the game."
        )
    elif len(player.solved) == 4:
        st.success("All four groups were marked correct.")
    elif player.done():
        st.error("Game over: four mistakes.")

    used = {index for group in player.solved for index in group}
    remaining = [word for index, word in enumerate(words) if index not in used]
    if remaining:
        st.subheader("Remaining words")
        show_board(remaining)

    if player.solved:
        st.subheader("Groups marked correct")
        for group in player.solved:
            st.success(group_text(words, group))

    if player.history:
        st.subheader("Guess history")
        st.dataframe(
            [
                {
                    "Turn": turn,
                    "Guess": group_text(words, guess),
                    "Response": feedback.replace("_", " "),
                }
                for turn, (guess, feedback) in enumerate(player.history, start=1)
            ],
            hide_index=True,
        )

    st.caption("Responses come from you; the app has no answers for this puzzle.")


def show_feedback_game(puzzles):
    st.write(
        "Watch the player guess one group at a time. "
        "The simulator checks each submitted guess against the dataset answers."
    )

    puzzle = choose_puzzle(puzzles, "game_puzzle")
    embedding, scoring = choose_scoring("game")

    mode = st.selectbox(
        "Feedback updates",
        ["With updates", "Without updates"],
        key="game_mode",
    )

    use_feedback = mode == "With updates"
    temperature = TEMPERATURES[(embedding, scoring)]
    st.caption(f"Validation-selected temperature: {temperature}")

    selection = (
        puzzle["id"], embedding, scoring, use_feedback, temperature
    )

    game = st.session_state.get("feedback_game")

    # A different puzzle or method requires a fresh player.
    if game and game["selection"] != selection:
        st.session_state.pop("feedback_game", None)
        game = None

    if st.button("Start / restart game"):
        st.session_state.pop("feedback_game", None)
        game = None

        with st.spinner("Preparing the player..."):
            try:
                scores = get_scores(puzzle["words"], embedding, scoring)
                player = BoardPlayer(
                    scores,
                    temperature=temperature,
                    use_feedback=use_feedback,
                )

                game = {
                    "selection": selection,
                    "player": player,
                    "guess": player.next_guess(),
                }
                st.session_state["feedback_game"] = game
            except Exception as error:
                st.error(f"Could not start the game: {error}")

    if game is None:
        show_board(puzzle["words"])
        st.info("Click Start / restart game to begin.")
        return

    # This player belongs to the current session, not the shared model cache.
    player = game["player"]

    # A click submits one guess; Streamlit then redraws the updated game.
    if not player.done():
        st.subheader("Suggested guess")
        st.write(f"**{group_text(puzzle['words'], game['guess'])}**")

        if st.button("Submit guess", type="primary"):
            with st.spinner("Checking the guess..."):
                guess = game["guess"]

                # Only the simulator sees the answers. The player gets a response.
                feedback = get_feedback(guess, puzzle["groups"])
                player.give_feedback(guess, feedback)

                game["guess"] = (
                    None if player.done() else player.next_guess()
                )

            # Redraw counters and the next guess after applying feedback.
            st.rerun()

    left, right = st.columns(2)
    left.metric("Groups solved", f"{len(player.solved)}/4")
    right.metric("Mistakes", f"{player.mistakes}/4")

    if player.history:
        feedback = player.history[-1][1]

        if feedback == "correct":
            st.success("Last guess: correct.")
        elif feedback == "one_away":
            st.warning("Last guess: one away. This counts as a mistake.")
        else:
            st.error("Last guess: wrong.")

    if len(player.solved) == 4:
        st.success(f"Puzzle solved with {player.mistakes} mistake(s).")
    elif player.done():
        st.error("Game over: four mistakes.")

    # Remove only correctly solved words from the displayed board.
    solved_positions = set()
    for group in player.solved:
        solved_positions.update(group)

    remaining = [
        word
        for index, word in enumerate(puzzle["words"])
        if index not in solved_positions
    ]

    if remaining:
        st.subheader("Remaining words")
        show_board(remaining)

    if player.solved:
        st.subheader("Solved groups")
        for group in player.solved:
            st.success(group_text(puzzle["words"], group))

    if player.history:
        st.subheader("Guess history")
        st.dataframe(
            [
                {
                    "Turn": turn,
                    "Guess": group_text(puzzle["words"], guess),
                    "Response": feedback.replace("_", " "),
                }
                for turn, (guess, feedback) in enumerate(
                    player.history, start=1
                )
            ],
            hide_index=True,
        )

    if player.done():
        show_answers(puzzle)

    st.caption(
        "Neither mode retrains the model. Without updates, the player still "
        "records solved groups and avoids repeated guesses, but keeps "
        "its original board weights."
    )


def show_results():
    """Display saved tables without running any experiments."""
    st.subheader("One-shot test results")
    st.write(
        "All 12 configurations used the same 95 held-out test puzzles. "
        "The tables below read saved results. The Numberbatch NN in this "
        "one-shot comparison is the original model trained with eight groups "
        "per puzzle. Live solver predictions and the saved gameplay results "
        "still use the more-negatives variant."
    )

    summary_path = ROOT / "results/test_summary.csv"

    if summary_path.exists():
        st.dataframe(
            pd.read_csv(summary_path),
            hide_index=True,
            column_config={
                "average_correct_groups": st.column_config.NumberColumn(
                    "Average correct groups /4", format="%.3f"
                ),
                "solve_rate": st.column_config.NumberColumn(
                    "Solve rate (0–1)", format="%.3f"
                ),
            },
        )
    else:
        st.info("The saved test summary was not found.")

    with st.expander("Paired comparisons and confidence intervals"):
        path = ROOT / "results/test_comparisons.csv"

        if path.exists():
            st.dataframe(pd.read_csv(path), hide_index=True)
            st.caption(
                "Positive differences favor NN scoring or whole-board search. "
                "Group differences are groups per puzzle. Win differences "
                "are proportions: 0.05 means five percentage points. "
                "Intervals are exploratory and not adjusted for "
                "multiple comparisons."
            )
        else:
            st.info("The saved comparisons were not found.")

    st.subheader("Guessing-order test results")
    path = ROOT / "results/guess_order_test_summary.csv"

    if path.exists():
        st.dataframe(pd.read_csv(path), hide_index=True)
        st.caption(
            "All strategies use feedback on the same 95 test puzzles. "
            "Only the next-guess strategy changes. "
            "The random strategy uses one fixed seed per puzzle."
        )
    else:
        st.info("The guessing-order test summary was not found.")

    st.subheader("Feedback gameplay test results")
    path = ROOT / "results/feedback_test_summary.csv"

    if path.exists():
        st.dataframe(pd.read_csv(path), hide_index=True)
        st.caption(
            "These runs used the same 95 test puzzles and "
            "validation-selected temperatures. Fully solved means all "
            "four groups found before four mistakes. Values are rounded."
        )
    else:
        st.info("The feedback test summary was not found.")


st.set_page_config(page_title="Connections AI Solver", layout="wide")
st.title("Connections AI Solver")

# All dataset tabs share this cached puzzle list.
puzzles = get_puzzles()

if not puzzles:
    st.error("No complete dataset puzzles were loaded.")
    st.stop()

solver_tab, custom_tab, feedback_tab, results_tab = st.tabs([
    "Puzzle Solver",
    "Custom Puzzle",
    "Feedback Game",
    "Experiment Results",
])

with solver_tab:
    show_solver(puzzles)

with custom_tab:
    show_custom_puzzle()

with feedback_tab:
    show_feedback_game(puzzles)

with results_tab:
    show_results()
