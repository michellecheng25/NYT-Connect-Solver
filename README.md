# NYT Connections Solver

Our CSCI 795 project compares different ways to solve NYT Connections puzzles.

We look at three questions:

- Does training a neural network work better than plain word similarity?
- Does whole-board search work better than greedy search?
- Does using feedback help the solver make better guesses?

## Setup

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

Install the packages:

```bash
python -m pip install -r requirements.txt
```

The dataset, GloVe, and Sentence-BERT download when first used.

For Numberbatch, download the English vectors separately:

```bash
mkdir -p data
curl -fL --retry 3 \
  -o data/numberbatch-en-19.08.txt.gz \
  https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-en-19.08.txt.gz
```

Keep the file compressed. Loading it for the first time takes longer because
the program creates a local cache.

Numberbatch vectors are from ConceptNet Numberbatch, under CC BY-SA 4.0:
https://github.com/commonsense/conceptnet-numberbatch

## Run the App

```bash
python -m streamlit run src/frontend/app.py
```

Open the Local URL shown in the terminal.

The app has four tabs:

- **Puzzle Solver:** pick a puzzle and compare embeddings, scoring methods,
  and search algorithms.
- **Custom Puzzle:** enter 16 unique words or phrases and view the predicted
  groups. Accuracy is not shown because no answers are provided.
- **Feedback Game:** watch the solver make one guess at a time. Click
  Submit guess to get feedback from the simulator.
- **Experiment Results:** view the saved test results.

The puzzle dropdown includes all dataset puzzles. The test result tables
only use the 95 held-out test puzzles.

Press Ctrl+C in the terminal to stop the app.

To run the original terminal demo:

```bash
python main.py
```

## How the Solver Works

The program generates all 1,820 possible groups of four words.

We compare GloVe, Sentence-BERT, and Numberbatch embeddings. Groups are
scored using either average cosine similarity or a trained neural network.

The feature-based NN uses the mean, spread, and six pairwise similarities
of the four word vectors. The pretrained embeddings stay unchanged
during training.

Greedy search picks groups one at a time. Whole-board search chooses the
four non-overlapping groups with the highest combined score.

For gameplay, BoardPlayer guesses one group at a time. The feedback
version removes possible boards that disagree with the simulator's response.

## Training

```bash
python train.py --embedding glove
python train.py --embedding sbert
python train.py --embedding numberbatch --more-negatives
```

Check the settings at the top of `train.py` before running.

The selected GloVe and Sentence-BERT NNs used learning rate 0.001.
The original Numberbatch NN used 0.0003 with the same eight-group sample.
A separate Numberbatch model used more negatives; the existing gameplay
experiments and live frontend still use that variant.

The best model is saved based on validation performance. Running training
again can overwrite that experiment's checkpoint.

Models in the main one-shot comparison:

```text
models/glove_group_scorer.pt
models/sbert_group_scorer.pt
models/numberbatch_group_scorer_original.pt
```

We also tested a set-based network:

```bash
python train.py --embedding numberbatch --architecture set
```

It is kept as a separate experiment and is not used by the app.

## Data

The dataset comes from:
https://huggingface.co/datasets/eric27n/NYT-Connections

Puzzles are split by date:

| Split      | Puzzles |
| ---------- | ------: |
| Training   |     439 |
| Validation |      94 |
| Testing    |      95 |

We use validation puzzles to choose settings and keep those settings fixed
for testing.

## Experiments

Compare plain similarity and NN scoring on validation puzzles:

```bash
python -m experiments.compare_validation \
  --embedding numberbatch \
  --search whole \
  --checkpoint models/numberbatch_group_scorer_original.pt
```

The final scoring and search experiment:

```bash
python -m experiments.evaluate_test
```

Its results are already saved. The script will not overwrite existing
test result files.

Analyze the saved results:

```bash
python -m experiments.analyze_test
```

Run feedback gameplay comparisons:

```bash
python -m experiments.evaluate_h3 \
  --embedding numberbatch \
  --scoring nn \
  --split test \
  --temperature 0.2
```

Compare the three guessing orders:

```bash
python -m experiments.evaluate_h3_orders \
  --embedding numberbatch \
  --scoring nn \
  --split test \
  --temperature 0.2
```

Replace `--embedding` and `--scoring` to run other setups.

Use the temperatures selected on validation:

| Scoring                  | Temperature |
| ------------------------ | ----------: |
| GloVe similarity         |        0.05 |
| GloVe NN                 |         0.2 |
| Sentence-BERT similarity |        0.05 |
| Sentence-BERT NN         |         0.2 |
| Numberbatch similarity   |        0.02 |
| Numberbatch NN           |         0.2 |

## Files

- `src/data.py`: loads and splits puzzles
- `src/embeddings.py`: loads the embeddings
- `src/scoring/`: similarity scoring, group features, and networks
- `src/training/`: labels and training samples
- `src/solving/`: search and gameplay code
- `src/evaluation/`: checks predicted groups
- `src/frontend/`: Streamlit app
- `experiments/`: experiment scripts
- `models/`: trained networks
- `results/`: saved results and summaries

Some summary tables are rounded. The per-puzzle CSV files contain the
values used for exact calculations.

## Original Numberbatch controlled comparison

On December 13, 2026, after reviewing the initial test results, we evaluated
the previously saved original Numberbatch NN without retraining or retuning.
The main one-shot CSVs now compare NNs trained with the same eight-example
sampling scheme. The previous complete comparison is preserved in
`results/test_summary_more_negatives.csv`,
`results/test_per_puzzle_more_negatives.csv`, and
`results/test_comparisons_more_negatives.csv`.

The original model's standalone results are in
`results/test_original_numberbatch_summary.csv` and
`results/test_original_numberbatch_per_puzzle.csv`.
See `results/original_numberbatch_test_notes.txt` for provenance and checks.
Feedback and guessing-order results still use the more-negatives model.
The live frontend predictions also still use that model; its saved one-shot
results table displays the controlled comparison with the original model.
