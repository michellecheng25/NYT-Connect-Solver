import torch
from torch import nn
import torch.nn.functional as F
from src.scorer import COMBINATIONS, PAIRS

# for every candidate group, its 6 word pairs as board positions (1820, 6)
_G = torch.tensor(COMBINATIONS)
PAIR_I = _G[:, [i for i, _ in PAIRS]]
PAIR_J = _G[:, [j for _, j in PAIRS]]


class GroupScorer(nn.Module):
    """
    Scores all 1820 candidate groups of a puzzle.
      1. a shared word network changes each word's vector
      2. a pair network scores every pair of words on the board
      3. each group's score comes from the mean and min of its 6 pair scores
         (min catches the one imposter word)
    the plain cosine similarity of the original vectors is also passed in, so the
    network starts from the plain similarity baseline and learns corrections to it.
    """

    def __init__(self, dim, hidden=128, dropout=0.2):
        super().__init__()
        self.config = {"dim": dim, "hidden": hidden, "dropout": dropout}

        self.word = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        # pair input: a*b, |a-b|, learned cosine, and plain cosine
        self.pair = nn.Sequential(
            nn.Linear(2 * hidden + 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # mean and min of learned pair scores and of plain cosine
        self.group = nn.Linear(4, 1)

        #start out scoring exactly like plain similarity (mean plain cosine);
        #with random weights here the model starts far worse than the baseline
        with torch.no_grad():
            self.group.weight.copy_(torch.tensor([[0.0, 0.0, 10.0, 0.0]]))
            self.group.bias.zero_()

    def forward(self, x):
        """x: (batch, 16, dim) word features -> (batch, 1820) group scores"""
        z = self.word(x)  # (B, 16, h)

        #plain cosine of the original vectors (already normalized; drop missing flag)
        v = x[..., :-1]
        plain = v @ v.transpose(1, 2)  # (B, 16, 16)

        #compare every word with every other word: (B, 16, 16, ...)
        a, b = z.unsqueeze(2), z.unsqueeze(1)
        zn = F.normalize(z, dim=-1)
        cos = zn @ zn.transpose(1, 2)
        pair_input = torch.cat([a * b, (a - b).abs(), cos.unsqueeze(-1), plain.unsqueeze(-1)], dim=-1)
        P = self.pair(pair_input).squeeze(-1)  # (B, 16, 16)

        #pick out the 6 pair scores inside each candidate group
        s = P[:, PAIR_I, PAIR_J]  # (B, 1820, 6)
        c = plain[:, PAIR_I, PAIR_J]
        feats = torch.stack([s.mean(-1), s.min(-1).values, c.mean(-1), c.min(-1).values], dim=-1)
        return self.group(feats).squeeze(-1)


def save_scorer(model, path):
    torch.save({"config": model.config, "state": model.state_dict()}, path)


def load_scorer(path):
    ckpt = torch.load(path)
    model = GroupScorer(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model
