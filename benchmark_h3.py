"""
Hypothesis 3 benchmark: an easy-to-read summary of playing with vs. without feedback.

    python benchmark_h3.py                                   # results/h3_numberbatch_test.csv
    python benchmark_h3.py --embedding glove --split all     # results/h3_glove_all.csv

Reads the per-puzzle results that evaluate_h3.py saves, so no games are replayed.
If evaluate_h3_orders.py was run with the same options, its results
(results/h3_orders_{embedding}_{split}.csv) are summarized too.

Writes:
    benchmarks/h3_{embedding}_{split}_summary.md
    benchmarks/figures/h3_{embedding}_{split}_results.pdf / .png
    benchmarks/figures/h3_{embedding}_{split}_groups_found.pdf / .png
    benchmarks/figures/h3_{embedding}_{split}_orders.pdf / .png   (if the orders file exists)

Each player plays the real game: one guess at a time, feedback after each guess
(correct / one away / wrong), until 4 groups are found or 4 mistakes are made.
    greedy       guesses the best-scoring group left; after "one away" it swaps one word (reference)
    no feedback  probabilities over all full boards, never updated during the game
    feedback     the same probabilities, but boards that disagree with each feedback are removed
"""
import argparse
import csv
import os
import sys
import numpy as np
from src.stats import make_rng, bootstrap_ci, paired_test, verdict
from src.summary_format import ci_text, p_text, p_eq, table, metric_panels, count_bars, SERIES_COLORS

PLAYERS = {"greedy": "Greedy (reference)", "static": "No feedback", "feedback": "Feedback"}
SHORT = {"greedy": "Greedy", "static": "No feedback", "feedback": "Feedback"}
ORDERS = {"confident": "Most confident", "top_board": "Top board, best group", "top_board_random": "Top board, random group"}
METRICS = [  # column suffix, label, how to show a mean, digits, higher is better
    ("groups_found", "Groups found (of 4)", "num", 2, True),
    ("won", "Games won", "pct", 1, True),
    ("mistakes", "Mistakes used (of 4)", "num", 2, False),
]


def load(path, names):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    present = [k for k in names if f"{k}_groups_found" in rows[0]]
    data = {k: {m: np.array([float(r[f"{k}_{m}"]) for r in rows]) for m, *_ in METRICS} for k in present}
    return rows, present, data


def show(x, kind, digits):
    return f"{100 * x:.{digits}f}%" if kind == "pct" else f"{x:.{digits}f}"


def show_ci(m, lo, hi, kind, digits, sign=""):
    if kind == "pct":
        return ci_text(100 * m, 100 * lo, 100 * hi, digits, sign) + (" points" if sign else "%")
    return ci_text(m, lo, hi, digits, sign)


def results_table(names, labels, data, rng, first="Player"):
    return table([first] + [label for _, label, *_ in METRICS],
                 [[labels[k]] + [show_ci(*bootstrap_ci(data[k][m], rng), kind, d) for m, _, kind, d, _ in METRICS]
                  for k in names])


def paired_rows(pairs, labels, data, rng):
    """table rows (b - a) and the tests, for each pair and metric"""
    rows, tests = [], {}
    for a, b in pairs:
        for m, label, kind, d, hib in METRICS:
            t = paired_test(data[a][m], data[b][m], rng)
            v = verdict(t, higher_is_better=hib)
            better, worse = (t["better"], t["worse"]) if hib else (t["worse"], t["better"])
            rows.append([f"{labels[b]} − {labels[a]}", label, show_ci(t["mean"], t["lo"], t["hi"], kind, d, "+"),
                         p_text(t["p"]), f"{better} / {worse} / {t['same']}", v])
            tests[a, b, m] = (t, v, better, worse)
    return rows, tests


PAIRED_HEADER = ["Comparison", "Metric", "Difference [95% CI]", "Wilcoxon p",
                 "Puzzles better / worse / same (for the first player named)", "Verdict"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding", default="numberbatch")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="benchmarks")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    name = f"h3_{args.embedding}_{args.split}"
    path = os.path.join(args.results, f"{name}.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Create it with:\n"
                 f"    python evaluate_h3.py --embedding {args.embedding} --split {args.split}")
    orders_path = os.path.join(args.results, f"h3_orders_{args.embedding}_{args.split}.csv")

    rng = make_rng(0)
    rows, players, data = load(path, PLAYERS)
    for k in ("static", "feedback"):
        if k not in players:
            sys.exit(f"{path} has no {k} columns")
    n = len(rows)
    findings, md = [], []

    # 1. results
    md += ["## Results", "", f"Mean [95% bootstrap CI over the {n} puzzles].", ""]
    md += results_table(players, PLAYERS, data, rng)

    # 2. paired tests
    pairs = [("static", "feedback")] + [(("greedy", k)) for k in ("feedback", "static") if "greedy" in players]
    body, tests = paired_rows(pairs, SHORT, data, rng)
    md += ["", "## Paired tests", "",
           "Second player minus first on the same puzzles. For mistakes, a negative difference is better. "
           "Significant = 95% CI excludes 0 and Wilcoxon p < 0.05 (exact test when 25 or fewer puzzles differ).", ""]
    md += table(PAIRED_HEADER, body)
    for m, label, kind, d, _ in METRICS:
        t, v, better, worse = tests["static", "feedback", m]
        findings.append(f"**{label}:** feedback {show(data['feedback'][m].mean(), kind, d)} vs. no feedback "
                        f"{show(data['static'][m].mean(), kind, d)}, difference "
                        f"{show_ci(t['mean'], t['lo'], t['hi'], kind, d, '+')}, {p_eq(t['p'])}: {v}. "
                        f"Feedback did better on {better} puzzles, worse on {worse}, the same on {t['same']}.")

    # 3. who won which games
    md += ["", "## Who won which games", ""]
    won = {k: data[k]["won"].astype(bool) for k in players}
    overlap = []
    for a, b in [("static", "feedback")] + ([("greedy", "feedback")] if "greedy" in players else []):
        x, y = won[a], won[b]
        overlap.append([f"{SHORT[b]} vs. {SHORT[a]}", int((x & y).sum()), int((y & ~x).sum()),
                        int((x & ~y).sum()), int((~x & ~y).sum())])
    md += table(["Players", "Both won", "Only the first won", "Only the second won", "Neither won"], overlap)
    findings.append(f"**Wins:** both players won {overlap[0][1]} games, only feedback won {overlap[0][2]}, "
                    f"only no feedback won {overlap[0][3]}, and neither won {overlap[0][4]}.")

    # 4. distributions
    md += ["", "## Groups found and mistakes per game", "",
           "Number of games with each result. Finding exactly 3 groups is impossible: with three right, "
           "the last four words must be the fourth.", ""]
    md += table(["Player"] + [f"{k} group{'' if k == 1 else 's'} found" for k in range(5)],
                [[SHORT[k]] + np.bincount(data[k]["groups_found"].astype(int), minlength=5).tolist() for k in players])
    md += [""]
    md += table(["Player"] + [f"{k} mistake{'' if k == 1 else 's'}" for k in range(5)],
                [[SHORT[k]] + np.bincount(data[k]["mistakes"].astype(int), minlength=5).tolist() for k in players])
    md += ["", "Mistakes in the games each player won:", ""]
    md += table(["Player", "Games won", "Average mistakes in those games"],
                [[SHORT[k], int(won[k].sum()), f"{data[k]['mistakes'][won[k]].mean():.2f}" if won[k].any() else "-"]
                 for k in players])

    # 5. puzzles where feedback did worse
    md += ["", "## Puzzles where the feedback player found fewer groups", ""]
    for other in [k for k in ("static", "greedy") if k in players]:
        diff = data["feedback"]["groups_found"] - data[other]["groups_found"]
        worse = np.flatnonzero(diff < 0)
        md += [f"Compared with {SHORT[other].lower()}: fewer groups on {len(worse)} puzzles, "
               f"more on {(diff > 0).sum()}, the same on {(diff == 0).sum()}.", ""]
        if len(worse):
            md += table(["Date", f"{SHORT[other]} groups", "Feedback groups", f"{SHORT[other]} won", "Feedback won"],
                        [[rows[i]["date"], int(data[other]["groups_found"][i]), int(data["feedback"]["groups_found"][i]),
                          "yes" if won[other][i] else "no", "yes" if won["feedback"][i] else "no"] for i in worse])
            md += [""]

    # 6. by split, when the file has more than one
    splits = list(dict.fromkeys(r["split"] for r in rows)) if "split" in rows[0] else []
    if len(splits) > 1:
        md += ["## By split", "", "Feedback minus no feedback, per split.", ""]
        body = []
        for sp in splits:
            mask = np.array([r["split"] == sp for r in rows])
            t = paired_test(data["static"]["groups_found"][mask], data["feedback"]["groups_found"][mask], rng)
            body.append([sp, int(mask.sum()),
                         f"{data['static']['groups_found'][mask].mean():.2f} → {data['feedback']['groups_found'][mask].mean():.2f}",
                         ci_text(t["mean"], t["lo"], t["hi"], 2, "+"), p_text(t["p"]), verdict(t),
                         f"{100 * data['static']['won'][mask].mean():.0f}% → {100 * data['feedback']['won'][mask].mean():.0f}%"])
        md += table(["Split", "Puzzles", "Groups found", "Difference [95% CI]", "Wilcoxon p", "Verdict", "Games won"], body)
        md += [""]

    # 7. guessing orders, if evaluate_h3_orders.py was run with the same options
    orders_data = None
    md += ["## Guessing orders (feedback player)", ""]
    if os.path.exists(orders_path):
        orows, orders, orders_data = load(orders_path, ORDERS)
        md += [f"From `{orders_path}` ({len(orows)} puzzles). Mean [95% bootstrap CI].", ""]
        md += results_table(orders, ORDERS, orders_data, rng, first="Guessing rule")
        if "confident" in orders and len(orders) > 1:
            body, otests = paired_rows([("confident", o) for o in orders if o != "confident"], ORDERS, orders_data, rng)
            md += ["", "Each rule minus the most-confident rule, on the same puzzles:", ""]
            md += table(PAIRED_HEADER, body)
            for o in orders:
                if o == "confident":
                    continue
                parts = []
                for m, label, kind, d, _ in METRICS:
                    t, v, *_ = otests["confident", o, m]
                    parts.append(f"{label.split(' (')[0].lower()} {show_ci(t['mean'], t['lo'], t['hi'], kind, d, '+')} "
                                 f"({p_eq(t['p'])}, {v})")
                findings.append(f"**{ORDERS[o]} vs. most confident:** " + "; ".join(parts) + ".")
    else:
        md += [f"Not included: `{orders_path}` not found. Create it with "
               f"`python evaluate_h3_orders.py --embedding {args.embedding} --split {args.split}`."]

    # figures
    figs = []
    if not args.no_plots:
        fig_dir = os.path.join(args.out, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        title = f"H3 on {n} {'test ' if args.split == 'test' else ''}puzzles ({args.embedding}, plain similarity)"
        colors = {k: SERIES_COLORS[i] for i, k in enumerate(PLAYERS)}  # fixed color per player
        panels = [(m, label.replace("Games won", "Games won (%)"), kind) for m, label, kind, *_ in METRICS]
        ci = lambda x: bootstrap_ci(x, rng)
        note = "Error bars: 95% bootstrap CI over puzzles."
        metric_panels(players, SHORT, colors, data, panels, ci, os.path.join(fig_dir, f"{name}_results"), title, note)
        count_bars(players, SHORT, colors, {k: data[k]["groups_found"] for k in players}, 4,
                   "Groups found (of 4)", os.path.join(fig_dir, f"{name}_groups_found"), title)
        figs = [("Results", f"figures/{name}_results.png"), ("Groups found", f"figures/{name}_groups_found.png")]
        if orders_data:
            ocolors = {o: SERIES_COLORS[i] for i, o in enumerate(ORDERS)}
            olabels = {"confident": "Most\nconfident", "top_board": "Top board,\nbest", "top_board_random": "Top board,\nrandom"}
            metric_panels(list(orders_data), olabels, ocolors, orders_data, panels, ci,
                          os.path.join(fig_dir, f"{name}_orders"), f"H3 guessing orders, feedback player ({args.embedding})", note)
            figs.append(("Guessing orders", f"figures/{name}_orders.png"))

    dates = [r["date"] for r in rows]
    header = [f"# Hypothesis 3 benchmark: feedback vs. no feedback ({args.embedding}, {args.split})", "",
              f"{n} puzzles ({min(dates)} to {max(dates)}). Generated by `benchmark_h3.py` from `{path}`. "
              "Every player plays the real game (4 mistakes allowed) from the same plain similarity scores.", "",
              "## Key findings (feedback vs. no feedback)", ""] + [f"- {f}" for f in findings]
    if figs:
        header += [""] + [f"![{t}]({p})" for t, p in figs]
    notes = ["", "## Notes", "",
             "- The greedy reference uses one piece of feedback: after \"one away\" it tries the best group that "
             "shares 3 words with that guess. The no-feedback player uses none.",
             "- The results file does not record the temperature; `evaluate_h3.py` uses 0.05 unless told otherwise.",
             "- The results file has no per-group results, so there is no breakdown by difficulty color here; "
             "`evaluate_h3.py` prints one.",
             "- Bootstrap CIs use 10,000 resamples with a fixed seed."]
    # number the sections in order (some are only there when the data has them)
    count = iter(range(1, 100))
    md = [f"## {next(count)}. {line[3:]}" if line.startswith("## ") else line for line in md]
    text = "\n".join(header + [""] + md + notes) + "\n"

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"{name}_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"wrote {out}" + (f" and {len(figs)} figures in {os.path.join(args.out, 'figures')}/" if figs else ""))


if __name__ == "__main__":
    main()
