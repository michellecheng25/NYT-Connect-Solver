"""
Shared statistics for summarizing results: bootstrap confidence intervals,
paired tests, and a plain-English verdict for a comparison.

Same method as evaluate_h1.py / evaluate_h2.py: 10,000 bootstrap resamples of
the puzzles (or groups) and a Wilcoxon signed-rank test on paired differences.
"""
import numpy as np
from scipy.stats import wilcoxon

B = 10000  # bootstrap resamples
ALPHA = 0.05


def make_rng(seed=0):
    return np.random.default_rng(seed)


def bootstrap_ci(x, rng):
    """mean and 95% confidence interval, resampling the values with replacement"""
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), (B, len(x)))
    means = x[idx].mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def wilcoxon_p(d):
    """
    Wilcoxon signed-rank p-value for paired differences d.
    Zeros (ties) are dropped. With few nonzero differences the exact test is used,
    since the normal approximation is too optimistic there.
    """
    d = np.asarray(d, dtype=float)
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        return 1.0
    method = "exact" if len(nonzero) <= 25 else "auto"
    return float(wilcoxon(nonzero, method=method).pvalue)


def paired_test(a, b, rng):
    """
    b - a on the same items.
    returns dict: mean difference, its 95% CI, Wilcoxon p, and how many items
    b did better / worse / the same on.
    """
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    mean, lo, hi = bootstrap_ci(d, rng)
    return {"mean": mean, "lo": lo, "hi": hi, "p": wilcoxon_p(d),
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "same": int((d == 0).sum())}


def verdict(test, higher_is_better=True):
    """
    'better', 'worse' or 'no difference' for b compared with a.
    significant = the 95% CI excludes 0 and Wilcoxon p < 0.05.
    """
    if test["p"] >= ALPHA or test["lo"] <= 0 <= test["hi"]:
        return "no significant difference"
    up = test["mean"] > 0
    return "significantly better" if up == higher_is_better else "significantly worse"
