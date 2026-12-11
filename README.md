# NYT Connections

## Project Statement and Project Goal

NYT Connections gives 16 words that must be split into four groups of four. Some words look like they fit more than one group.

Our main research question is: How do training, search methods, and game feedback affect the accuracy of an AI solving NYT Connections puzzles?

We test three hypotheses:

1. A model trained on past puzzles scores candidate groups better than plain word similarity, especially for wordplay, spelling, and trivia groups. We compare several pretrained embeddings.
2. Choosing all four groups together finds more correct groups than choosing one group at a time.
3. Updating possible solutions after game feedback improves solving performance. We also compare guessing orders.

## Set Up

Run these commands from the project folder.

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on Mac or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

The first run downloads the dataset and any required pretrained models. Internet access is needed, and downloads may take a few minutes.

## Demo

Run the terminal demo:

```bash
python main.py
```

This prints predictions and answers for the first puzzle, followed by results across ten puzzles.

Run the Streamlit interface:

```bash
python -m streamlit run src/frontend/app.py
```

Open the Local URL printed in the terminal, usually http://localhost:8501.

Choose a puzzle and click **Run solver** to see its predictions and accuracy. Expand **Show correct answers** to compare the groups. Use **Evaluate first 10 puzzles** to see the preliminary results.

The current demo uses GloVe similarity scoring and greedy search.

Press **Ctrl+C** in the terminal to stop the app.

## Training

```bash
python train.py
```

The current training script trains a small group-scoring network using frozen Sentence-BERT embeddings. It checks greedy-search performance on validation puzzles and saves the best checkpoint to:

```text
models/sbert_group_scorer.pt
```

Running training again can overwrite this checkpoint. Back up any model you want to keep.

## Running Experiments

Run these commands from the project root.

Compare plain Sentence-BERT similarity with the saved trained NN on validation puzzles:

```bash
python -m experiments.compare_validation
```

Compare greedy and whole-board search using plain GloVe scoring:

```bash
python -m experiments.evaluate_h2 --embedding glove --split val
```

Compare feedback strategies using plain GloVe scoring:

```bash
python -m experiments.evaluate_h3 --embedding glove --split val
```

Compare guessing orders using plain GloVe scoring:

```bash
python -m experiments.evaluate_h3_orders --embedding glove --split val
```

These examples use validation puzzles. The test puzzles are reserved for final evaluation.

The search and feedback experiments save CSV results in `results/`.

## Folder Layout

- `src/data.py`: loads puzzles and creates date-based splits
- `src/embeddings.py`: loads GloVe, Numberbatch, and Sentence-BERT
- `src/scoring/`: plain similarity scoring, group features, and NN structure
- `src/training/`: training labels and candidate sampling
- `src/solving/`: greedy search, whole-board search, and game simulation
- `src/evaluation/`: counts exact group matches
- `src/frontend/`: Streamlit interface
- `experiments/`: scripts for comparing methods
- `models/`: saved neural-network checkpoints
- `results/`: experiment outputs

The main entry points are `main.py` for the terminal demo,
`train.py` for training, and `play_live.py` for interactive play.
