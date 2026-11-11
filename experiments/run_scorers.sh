#!/bin/bash
# Hypothesis 1: train the scorer on every embedding, 5 seeds each,
# with and without extra weight on "one away" (hard) groups.
#
#   bash experiments/run_scorers.sh
#
# results go to results/<embedding>_hw<hard weight>_seed<seed>.json

cd "$(dirname "$0")/.."
mkdir -p results/logs

for embedding in glove numberbatch sbert; do
  for hw in 3 1; do
    for seed in 0 1 2 3 4; do
      name="${embedding}_hw${hw}_seed${seed}"
      echo "training $name"
      venv/bin/python train.py --embedding "$embedding" --hard-weight "$hw" --seed "$seed" \
        > "results/logs/$name.txt" 2>&1
      tail -n 1 "results/logs/$name.txt"
    done
  done
done
