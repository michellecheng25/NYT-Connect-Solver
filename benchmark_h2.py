"""
Hypothesis 2 benchmark: an easy-to-read summary of whole-board vs. greedy solving.

    python benchmark_h2.py                                   # results/h2_numberbatch_test.csv
    python benchmark_h2.py --embedding glove --split all     # results/h2_glove_all.csv

Reads the per-puzzle results that evaluate_h2.py saves, so nothing is rerun.

Writes:
    benchmarks/h2_{embedding}_{split}_summary.md
    benchmarks/figures/h2_{embedding}_{split}_results.pdf / .png
    benchmarks/figures/h2_{embedding}_{split}_groups_found.pdf / .png

Each solver makes one full answer (four groups) per puzzle, with no feedback:
    random       a random split of the 16 words (reference)
    greedy       picks the best-scoring group, then the best of what's left, and so on
    whole-board  the four non-overlapping groups with the highest total score
"""
import argparse
import csv
import os
import sys
import numpy as np
from src.stats import make_rng, bootstrap_ci, paired_test, verdict
from src.summary_format import ci_text, p_text, p_eq, table, metric_panels, count_bars, SERIES_COLORS

SOLVERS = {"random": "Random", "greedy": "Greedy", "whole": "Whole-board"}
METRICS = [  # column suffix, label, how to show a mean, digits
    ("groups_found", "Groups found (of 4)", "num", 2),
    ("solved", "Puzzles solved", "pct", 1),
    ("words_correct", "Words placed correctly (of 16)", "num", 2),
]
RANK_BUCKETS = [(1, 1, "1 (top board)"), (2, 10, "2-10"), (11, 100, "11-100"),
                (101, 1000, "101-1,000"), (1001, float("inf"), "over 1,000")]


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    solvers = [s for s in SOLVERS if f"{s}_groups_found" in rows[0]]
    data = {s: {m: np.array([float(r[f"{s}_{m}"]) for r in rows]) for m, *_ in METRICS} for s in solvers}
    return rows, solvers, data


def show(x, kind, digits):
    """a mean as text: '1.19' or '11.6%'"""
    return f"{100 * x:.{digits}f}%" if kind == "pct" else f"{x:.{digits}f}"


def show_ci(m, lo, hi, kind, digits, sign=""):
    if kind == "pct":
        return ci_text(100 * m, 100 * lo, 100 * hi, digits, sign) + (" points" if sign else "%")
    return ci_text(m, lo, hi, digits, sign)


def plots(solvers, data, rng, stem, title):
    colors = {s: SERIES_COLORS[i] for i, s in enumerate(SOLVERS)}  # fixed color per solver
    panels = [(m, label.replace("Puzzles solved", "Puzzles solved (%)"), kind) for m, label, kind, _ in METRICS]
    metric_panels(solvers, SOLVERS, colors, data, panels, lambda x: bootstrap_ci(x, rng), f"{stem}_results",
                  title, "Error bars: 95% bootstrap CI over puzzles.")
    count_bars(solvers, SOLVERS, colors, {s: data[s]["groups_found"] for s in solvers}, 4,
               "Groups found (of 4)", f"{stem}_groups_found", title)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding", default="numberbatch")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="benchmarks")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    name = f"h2_{args.embedding}_{args.split}"
    path = os.path.join(args.results, f"{name}.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Create it with:\n"
                 f"    python evaluate_h2.py --embedding {args.embedding} --split {args.split}")

    rng = make_rng(0)
    rows, solvers, data = load(path)
    n = len(rows)
    for s in ("greedy", "whole"):
        if s not in solvers:
            sys.exit(f"{path} has no {s} columns")
    findings, md = [], []

    # 1. results
    md += ["## 1. Results", "", f"Mean [95% bootstrap CI over the {n} puzzles].", ""]
    md += table(["Solver"] + [label for _, label, *_ in METRICS],
                [[SOLVERS[s]] + [show_ci(*bootstrap_ci(data[s][m], rng), kind, d) for m, _, kind, d in METRICS]
                 for s in solvers])

    # 2. paired tests
    pairs = [("greedy", "whole")] + [("random", s) for s in ("greedy", "whole") if "random" in solvers]
    md += ["", "## 2. Paired tests", "",
           "Second solver minus first on the same puzzles. Significant = 95% CI excludes 0 and Wilcoxon p < 0.05 "
           "(exact test when 25 or fewer puzzles differ).", ""]
    rows2 = []
    for a, b in pairs:
        for m, label, kind, d in METRICS:
            t = paired_test(data[a][m], data[b][m], rng)
            v = verdict(t)
            rows2.append([f"{SOLVERS[b]} − {SOLVERS[a]}", label, show_ci(t["mean"], t["lo"], t["hi"], kind, d, "+"),
                          p_text(t["p"]), f"{t['better']} / {t['worse']} / {t['same']}", v])
            if (a, b) == ("greedy", "whole"):
                findings.append(f"**{label}:** whole-board {show(data['whole'][m].mean(), kind, d)} vs. greedy "
                                f"{show(data['greedy'][m].mean(), kind, d)}, difference "
                                f"{show_ci(t['mean'], t['lo'], t['hi'], kind, d, '+')}, {p_eq(t['p'])}: {v}. "
                                f"Whole-board did better on {t['better']} puzzles, worse on {t['worse']}, "
                                f"the same on {t['same']}.")
    md += table(["Comparison", "Metric", "Difference [95% CI]", "Wilcoxon p",
                 "Puzzles better / worse / same", "Verdict"], rows2)

    # 3. distribution of groups found
    md += ["", "## 3. How many groups each solver found", "",
           "Number of puzzles with 0-4 groups found. Exactly 3 is impossible: if three groups are right, "
           "the last four words must be the fourth.", ""]
    md += table(["Solver"] + [f"{k} group{'' if k == 1 else 's'}" for k in range(5)],
                [[SOLVERS[s]] + np.bincount(data[s]["groups_found"].astype(int), minlength=5).tolist()
                 for s in solvers])

    # 4. disagreements
    d = data["whole"]["groups_found"] - data["greedy"]["groups_found"]
    md += ["", "## 4. Puzzles where greedy beat whole-board", "",
           f"Whole-board found more groups on {(d > 0).sum()} puzzles, greedy on {(d < 0).sum()}, "
           f"and they tied on {(d == 0).sum()}.", ""]
    worse = np.flatnonzero(d < 0)
    if len(worse):
        md += table(["Date", "Greedy groups", "Whole-board groups"] + (["True board rank"] if "true_board_rank" in rows[0] else []),
                    [[rows[i]["date"], int(data["greedy"]["groups_found"][i]), int(data["whole"]["groups_found"][i])]
                     + ([rows[i]["true_board_rank"]] if "true_board_rank" in rows[0] else []) for i in worse])

    # 5. true board rank
    if "true_board_rank" in rows[0]:
        r = np.array([float(x["true_board_rank"]) for x in rows])
        solved = data["whole"]["solved"].astype(bool)
        md += ["", "## 5. Where the correct answer ranks among all boards", "",
               "Rank of the correct full solution among all 2,627,625 ways to split the 16 words, by total "
               "group score (1 = the highest-scoring board, the one whole-board submits).", ""]
        md += table(["True board rank", "Puzzles", "Whole-board solved"],
                    [[label, int(((r >= lo) & (r <= hi)).sum()), int((solved & (r >= lo) & (r <= hi)).sum())]
                     for lo, hi, label in RANK_BUCKETS])
        md += ["", f"Median rank {np.median(r):,.0f}; the correct board is in the top 1,000 for "
                   f"{(r <= 1000).sum()} of {n} puzzles."]
        findings.append(f"**Ceiling for whole-board:** the correct board is the top-scoring board in {(r == 1).sum()} "
                        f"of {n} puzzles; whole-board solved {solved.sum()}. The median rank of the correct board "
                        f"is {np.median(r):,.0f}.")

    # 6. by split, when the file has more than one
    splits = list(dict.fromkeys(x["split"] for x in rows)) if "split" in rows[0] else []
    if len(splits) > 1:
        md += ["", "## 6. By split", "", "Groups found per puzzle, whole-board minus greedy.", ""]
        body = []
        for sp in splits:
            mask = np.array([x["split"] == sp for x in rows])
            t = paired_test(data["greedy"]["groups_found"][mask], data["whole"]["groups_found"][mask], rng)
            body.append([sp, int(mask.sum()), f"{data['greedy']['groups_found'][mask].mean():.2f}",
                         f"{data['whole']['groups_found'][mask].mean():.2f}",
                         ci_text(t["mean"], t["lo"], t["hi"], 2, "+"), p_text(t["p"]), verdict(t)])
        md += table(["Split", "Puzzles", "Greedy", "Whole-board", "Difference [95% CI]", "Wilcoxon p", "Verdict"], body)

    # figures
    figs = []
    if not args.no_plots:
        fig_dir = os.path.join(args.out, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        title = f"H2 on {n} {'test ' if args.split == 'test' else ''}puzzles ({args.embedding}, plain similarity)"
        plots(solvers, data, rng, os.path.join(fig_dir, name), title)
        figs = [("Results", f"figures/{name}_results.png"), ("Groups found", f"figures/{name}_groups_found.png")]

    dates = [x["date"] for x in rows]
    header = [f"# Hypothesis 2 benchmark: whole-board vs. greedy ({args.embedding}, {args.split})", "",
              f"{n} puzzles ({min(dates)} to {max(dates)}). Generated by `benchmark_h2.py` from `{path}`. "
              "Each solver gives one full answer per puzzle with no feedback; all use plain similarity scores.", "",
              "## Key findings (whole-board vs. greedy)", ""] + [f"- {f}" for f in findings]
    if figs:
        header += [""] + [f"![{t}]({p})" for t, p in figs]
    notes = ["", "## Notes", "",
             "- Words placed correctly gives partial credit: each predicted group is matched to a different real "
             "group so the total overlap is as large as possible. Even a random answer scores about 7 of 16.",
             "- The results file has no per-group results, so there is no breakdown by difficulty color here; "
             "`evaluate_h2.py` prints one.",
             "- Bootstrap CIs use 10,000 resamples with a fixed seed."]
    text = "\n".join(header + [""] + md + notes) + "\n"

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"{name}_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"wrote {out}" + (f" and {len(figs)} figures in {os.path.join(args.out, 'figures')}/" if figs else ""))


if __name__ == "__main__":
    main()
