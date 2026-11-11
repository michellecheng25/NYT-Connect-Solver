"""
Train the neural group scorer.

    python train.py --embedding glove
    python train.py --embedding numberbatch --hard-weight 5

Trains on the oldest 70% of puzzles, picks the best epoch on the next 15%
(validation), and never looks at the newest 15% (test).

Each run saves results/<embedding>_hw<hard weight>_seed<seed>.pt (the model)
and .json (its best validation scores), so runs don't overwrite each other.
"""
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from src.data import load_puzzles, date_split
from src.features import load_features, TRUE, HARD
from src.model import GroupScorer, save_scorer, PAIR_I, PAIR_J


def loss_weights(y, pos_weight, hard_weight):
    """right answers and "one away" groups count extra in the loss"""
    w = torch.ones(y.shape)
    w[y == HARD] = hard_weight
    w[y == TRUE] = pos_weight
    return w


def rank_metrics(scores, y):
    """
    scores, y: (n puzzles, 1820). how high do the true groups rank?
        top1      how often the best-scored group is a real group
        top10     real groups in the top 10 (out of 4)
        avg_rank  average position of a real group (1 = best)
    """
    order = np.argsort(-scores, axis=1)
    is_true = np.take_along_axis(y, order, axis=1) == TRUE
    return {
        "top1": is_true[:, 0].mean(),
        "top10": is_true[:, :10].sum(axis=1).mean(),
        "avg_rank": np.argwhere(is_true)[:, 1].mean() + 1,
    }


def plain_scores(X):
    """plain similarity (no training) on the cached features, for comparison"""
    V = X[..., :-1]  # drop the missing flag
    S = V @ V.transpose(0, 2, 1)
    return S[:, PAIR_I.numpy(), PAIR_J.numpy()].mean(axis=-1)


def predict(model, X, batch=64):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).numpy()


def show(name, m):
    print(f"{name:<8} top1 {m['top1']:.2f}  top10 {m['top10']:.2f}/4  avg rank {m['avg_rank']:.0f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", default="glove")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--pos-weight", type=float, default=50)
    parser.add_argument("--hard-weight", type=float, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    puzzles = load_puzzles()
    X, y = load_features(puzzles, args.embedding)
    train, val, _ = date_split(np.arange(len(puzzles)))
    print(f"{len(train)} train, {len(val)} val puzzles")

    X_train, y_train = torch.tensor(X[train]), torch.tensor(y[train])
    X_val, y_val = torch.tensor(X[val]), y[val]
    plain = rank_metrics(plain_scores(X[val]), y_val)
    show("plain", plain)

    model = GroupScorer(X.shape[-1], args.hidden, args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    name = f"{args.embedding}_hw{args.hard_weight:g}_seed{args.seed}"
    path = f"results/{name}.pt"
    best, best_metrics, best_epoch, bad_epochs = -1, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(X_train))
        total = 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            logits = model(X_train[idx])
            target = (y_train[idx] == TRUE).float()
            weight = loss_weights(y_train[idx], args.pos_weight, args.hard_weight)
            loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        m = rank_metrics(predict(model, X_val), y_val)
        print(f"epoch {epoch:>2}  loss {total / len(perm):.3f}  ", end="")
        show("val", m)

        #keep the best epoch; stop when validation hasn't improved for a while
        if m["top10"] > best:
            best, best_metrics, best_epoch, bad_epochs = m["top10"], m, epoch, 0
            save_scorer(model, path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    #save the settings and scores of this run for summarizing later
    with open(f"results/{name}.json", "w") as f:
        json.dump({
            "settings": vars(args),
            "best_epoch": best_epoch,
            "val": {k: float(v) for k, v in best_metrics.items()},
            "plain_val": {k: float(v) for k, v in plain.items()},
        }, f, indent=2)

    print(f"best val top10 {best:.2f}/4 (epoch {best_epoch}), saved to {path}")


if __name__ == "__main__":
    main()
