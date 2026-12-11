"""
Hypothesis 1 benchmark: an easy-to-read summary of the trained scorer vs. plain similarity.

    python benchmark_h1.py

Reads the per-group ranks that evaluate_h1.py saves (on the h1-trained-scorer branch),
so nothing is retrained or rerun:
    results/h1_test_groups.csv      every real test group's rank under each scorer (required)
    experiments/group_types.csv     hand-tagged group types (optional)
    results/{emb}_hw{hw}_seed*.json training runs from train.py (optional)

Writes:
    benchmarks/h1_summary.md        tables, verdicts and key findings
    benchmarks/figures/h1_by_color.pdf / .png
    benchmarks/figures/h1_by_type.pdf / .png

A rank is where a real group lands among the puzzle's 1,820 possible groups (1 = best).
A group counts as "found" by a scorer if its rank is 10 or better.
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
import numpy as np
from src.stats import make_rng, bootstrap_ci, paired_test, verdict
from src.summary_format import pct, ci_text, p_text, p_eq, table, chart_style, SERIES_COLORS

COLORS = ["yellow", "green", "blue", "purple"]
NAMES = {"glove": "GloVe", "numberbatch": "Numberbatch", "sbert": "Sentence-BERT"}
TOP = 10  # a group is "found" if its rank is at most this
# types H1 predicts gain the most from training (the rest is "meaning")
NON_MEANING = ["wordplay", "knowledge", "fill_blank"]
PLAIN_COLOR, TRAINED_COLOR = SERIES_COLORS[0], SERIES_COLORS[1]


def load_groups(path):
    """rows of the ranks file, with ranks as floats"""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    embeddings = [c[len("rank_plain_"):] for c in rows[0] if c.startswith("rank_plain_")]
    for r in rows:
        r["level"] = int(r["level"])
        for e in embeddings:
            r[f"plain_{e}"] = float(r[f"rank_plain_{e}"])
            r[f"trained_{e}"] = float(r[f"rank_trained_{e}"])
    return rows, embeddings


def load_tags(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {(r["date"], r["group_name"]): r["type"] for r in csv.DictReader(f) if r["type"]}


def load_runs(folder):
    """training runs from train.py, grouped by (embedding, hard weight)"""
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "*_hw*_seed*.json"))):
        with open(path) as f:
            r = json.load(f)
        s = r["settings"]
        runs[s["embedding"], s["hard_weight"]].append(r)
    return runs


def per_puzzle(rows, scorer):
    """per-puzzle metrics for one scorer: real groups in the top 10 and average rank"""
    by_date = defaultdict(list)
    for r in rows:
        by_date[r["date"]].append(r[scorer])
    ranks = np.array([by_date[d] for d in by_date])  # (puzzles, 4)
    return {"top10": (ranks <= TOP).sum(axis=1).astype(float),
            "avg_rank": ranks.mean(axis=1)}


def phrase(v):
    """verdict -> words that fit after 'training'"""
    return {"significantly better": "significantly improves", "significantly worse": "significantly hurts",
            "no significant difference": "makes no significant difference to"}[v]


def found_share_ci(ranks, rng):
    """% of groups in the top 10, with a 95% bootstrap CI over groups"""
    m, lo, hi = bootstrap_ci(ranks <= TOP, rng)
    return 100 * m, 100 * lo, 100 * hi


def plot_breakdown(rows, embeddings, key, categories, labels, title, path_stem, rng):
    """small multiples: one panel per embedding, plain vs trained % in top 10 for each category"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_style(plt)
    fig, axes = plt.subplots(1, len(embeddings), figsize=(3.2 * len(embeddings), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(categories))
    w = 0.38
    top = 0
    for ax, e in zip(axes, embeddings):
        for j, (kind, color) in enumerate([("plain", PLAIN_COLOR), ("trained", TRAINED_COLOR)]):
            vals, err_lo, err_hi = [], [], []
            for c in categories:
                ranks = np.array([r[f"{kind}_{e}"] for r in rows if key(r) == c])
                m, lo, hi = found_share_ci(ranks, rng) if len(ranks) else (0, 0, 0)
                vals.append(m)
                err_lo.append(m - lo)
                err_hi.append(hi - m)
                top = max(top, hi)
            ax.bar(x + (j - 0.5) * (w + 0.02), vals, w, color=color, label=kind, zorder=2)
            ax.errorbar(x + (j - 0.5) * (w + 0.02), vals, yerr=[err_lo, err_hi], fmt="none",
                        ecolor="#191919", elinewidth=0.8, capsize=2, zorder=3)
        ax.set_title(NAMES.get(e, e), fontsize=9)
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel(f"% of real groups in top {TOP}")
    axes[0].set_ylim(0, max(10, top * 1.1))
    axes[-1].legend(frameon=False, loc="upper right")
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.005, "Error bars: 95% bootstrap CI over groups. Trained ranks are averaged over 5 seeds.",
             ha="center", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="results/h1_test_groups.csv")
    parser.add_argument("--tags", default="experiments/group_types.csv")
    parser.add_argument("--runs", default="results")
    parser.add_argument("--out", default="benchmarks")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"{args.input} not found. Create it on the h1-trained-scorer branch with:\n"
                 "    bash experiments/run_scorers.sh   # train the models (once)\n"
                 "    python evaluate_h1.py")

    rng = make_rng(0)
    rows, embeddings = load_groups(args.input)
    tags = load_tags(args.tags)
    for r in rows:
        r["type"] = tags.get((r["date"], r["group_name"]), "")
    runs = load_runs(args.runs)

    dates = list(dict.fromkeys(r["date"] for r in rows))
    scorers = [(f"{k}_{e}", f"{NAMES.get(e, e)} {k}") for e in embeddings for k in ("plain", "trained")]
    metrics = {s: per_puzzle(rows, s) for s, _ in scorers}
    ranks = {s: np.array([r[s] for r in rows]) for s, _ in scorers}

    md, findings = [], []

    # 1. leaderboard
    # best first by real groups in the top 10; on a tie the plain scorer goes first (it is simpler)
    board = sorted(scorers, key=lambda s: (-round(metrics[s[0]]["top10"].mean(), 6), s[0].startswith("trained")))
    lead = []
    for s, name in board:
        m = metrics[s]
        lead.append([name, ci_text(*bootstrap_ci(m["top10"], rng)), pct(ranks[s] <= TOP),
                     f"{np.median(ranks[s]):.0f}", ci_text(*bootstrap_ci(m["avg_rank"], rng), digits=0)])
    best_s, best_name = board[0]
    tied = [n for s, n in board[1:] if np.isclose(metrics[s]["top10"].mean(), metrics[best_s]["top10"].mean())]
    findings.append(f"**Best scorer: {best_name}**{' (tied with ' + ', '.join(tied) + ')' if tied else ''}. "
                    f"It puts {metrics[best_s]['top10'].mean():.2f} of the 4 real groups in its top {TOP} per puzzle "
                    f"({pct(ranks[best_s] <= TOP)} of all real groups).")
    md += ["## 1. Leaderboard", "",
           f"All six scorers on the {len(dates)} test puzzles, best first. Mean [95% bootstrap CI over puzzles].", ""]
    md += table(["Scorer", f"Real groups in top {TOP} (of 4)", f"% of groups in top {TOP}",
                 "Median rank", "Average rank"], lead)

    # 2. does training help?
    md += ["", "## 2. Does training help?", "",
           "Trained minus plain on the same puzzles. Significant = 95% CI excludes 0 and Wilcoxon p < 0.05.", ""]
    rows2 = []
    for e in embeddings:
        p, t = metrics[f"plain_{e}"], metrics[f"trained_{e}"]
        for key, label, hib, digits in [("top10", f"Real groups in top {TOP}", True, 2),
                                        ("avg_rank", "Average rank (lower = better)", False, 1)]:
            test = paired_test(p[key], t[key], rng)
            v = verdict(test, higher_is_better=hib)
            better, worse = (test["better"], test["worse"]) if hib else (test["worse"], test["better"])
            rows2.append([NAMES.get(e, e), label, f"{p[key].mean():.{min(digits, 2) if hib else 0}f}",
                          f"{t[key].mean():.{min(digits, 2) if hib else 0}f}",
                          ci_text(test["mean"], test["lo"], test["hi"], digits, "+"), p_text(test["p"]),
                          f"{better} / {worse} / {test['same']}", v])
            if key == "top10":
                findings.append(f"**{NAMES.get(e, e)}:** training {phrase(v)} how many real groups reach the top {TOP} "
                                f"({p[key].mean():.2f} → {t[key].mean():.2f} per puzzle, {p_eq(test['p'])}).")
    md += table(["Embedding", "Metric", "Plain", "Trained", "Difference [95% CI]", "Wilcoxon p",
                 "Puzzles trained better / worse / same", "Verdict"], rows2)

    # 3. best scorer vs the rest
    md += ["", "## 3. Is the best scorer really better?", "",
           f"{best_name} minus each other scorer, real groups in top {TOP} per puzzle.", ""]
    rows3 = []
    for s, name in board[1:]:
        test = paired_test(metrics[s]["top10"], metrics[best_s]["top10"], rng)
        rows3.append([name, ci_text(test["mean"], test["lo"], test["hi"], 2, "+"), p_text(test["p"]), verdict(test)])
    md += table([f"{best_name} vs.", "Difference [95% CI]", "Wilcoxon p", f"{best_name} is…"], rows3)

    # 4 and 5. breakdowns by color and by type
    def breakdown(title, intro, categories, key, label_of):
        out = ["", title, "", intro, ""]
        header = ["", "n"] + [f"{NAMES.get(e, e)}: plain → trained" for e in embeddings]
        body = []
        for c in categories:
            sel = [r for r in rows if key(r) == c]
            cells = [label_of(c), str(len(sel))]
            for e in embeddings:
                p = np.array([r[f"plain_{e}"] for r in sel])
                t = np.array([r[f"trained_{e}"] for r in sel])
                cells.append(f"{pct(p <= TOP)} → {pct(t <= TOP)} (median rank {np.median(p):.0f} → {np.median(t):.0f})")
            body.append(cells)
        return out + table(header, body)

    md += breakdown("## 4. By difficulty color",
                    f"% of real groups in the top {TOP}, and median rank. 95 groups per color.",
                    range(4), lambda r: r["level"], lambda c: COLORS[c])
    hardest = min(range(4), key=lambda c: np.mean([r[best_s] <= TOP for r in rows if r["level"] == c]))
    easiest = max(range(4), key=lambda c: np.mean([r[best_s] <= TOP for r in rows if r["level"] == c]))
    findings.append(f"**Difficulty matters most.** Even {best_name} finds "
                    f"{pct([r[best_s] <= TOP for r in rows if r['level'] == easiest])} of {COLORS[easiest]} groups "
                    f"but {pct([r[best_s] <= TOP for r in rows if r['level'] == hardest])} of {COLORS[hardest]} groups.")

    # "meaning" first, then the types H1 is about
    types = sorted({r["type"] for r in rows if r["type"]}, key=lambda t: (t != "meaning", t))
    type_n = {t: sum(r["type"] == t for r in rows) for t in types}
    if types:
        n_tagged = sum(1 for r in rows if r["type"])
        md += breakdown("## 5. By group type (Hypothesis 1's main claim)",
                        f"{n_tagged} hand-tagged test groups. H1 predicts the biggest training gains on "
                        f"{', '.join(NON_MEANING)} groups. Types with fewer than 20 groups are marked *; "
                        "treat them as rough.",
                        types, lambda r: r["type"], lambda c: c + ("*" if sum(r["type"] == c for r in rows) < 20 else ""))
        # the claim: gain on non-meaning types vs meaning types, per embedding
        md += ["", "Training gain in % of groups in the top 10 (trained minus plain):", ""]
        claim_rows, claim_holds = [], []
        for e in embeddings:
            gains = {}
            for name, sel_types in [("meaning", ["meaning"]), ("other types", NON_MEANING)]:
                sel = [r for r in rows if r["type"] in sel_types]
                if sel:
                    d = np.array([(r[f"trained_{e}"] <= TOP) - (r[f"plain_{e}"] <= TOP) for r in sel], dtype=float)
                    gains[name] = (100 * d.mean(), len(sel))
            if len(gains) == 2:
                holds = gains["other types"][0] > gains["meaning"][0] and gains["other types"][0] > 0
                claim_holds.append(holds)
                claim_rows.append([NAMES.get(e, e), f"{gains['meaning'][0]:+.1f} points (n={gains['meaning'][1]})",
                                   f"{gains['other types'][0]:+.1f} points (n={gains['other types'][1]})",
                                   "yes" if holds else "no"])
        md += table(["Embedding", "Gain on meaning groups", f"Gain on {' / '.join(NON_MEANING)}",
                     "Bigger gain on the other types, as H1 predicts?"], claim_rows)
        if claim_rows:
            non_meaning_found = max(np.mean([r[s] <= TOP for r in rows if r["type"] in NON_MEANING]) for s, _ in scorers)
            findings.append(f"**H1's group-type claim is {'supported' if all(claim_holds) else 'not supported'}.** "
                            f"Training's gain on {'/'.join(NON_MEANING)} groups is larger than on meaning groups for "
                            f"{sum(claim_holds)} of {len(claim_holds)} embeddings, and no scorer gets more than "
                            f"{100 * non_meaning_found:.0f}% of those groups into its top {TOP}.")

    # 6. failures
    best_rank = np.min([ranks[s] for s, _ in scorers], axis=0)
    missed = best_rank > TOP
    md += ["", "## 6. Failures", "",
           f"**{missed.sum()} of {len(rows)} real groups ({pct(missed)}) are outside the top {TOP} for all six scorers.** "
           "By color: " + ", ".join(f"{COLORS[c]} {pct(missed[[r['level'] == c for r in rows]])}" for c in range(4)) + ".",
           "", "The 10 hardest groups (best rank any scorer gives them):", ""]
    order = np.argsort(-best_rank)[:10]
    md += table(["Date", "Group", "Color", "Type", "Words", "Best rank"],
                [[rows[i]["date"], rows[i]["group_name"], COLORS[rows[i]["level"]], rows[i]["type"] or "-",
                  rows[i]["words"], f"{best_rank[i]:.0f}"] for i in order])
    findings.append(f"**Most groups are never found.** {missed.sum()} of {len(rows)} real groups ({pct(missed)}) "
                    f"are outside the top {TOP} for every scorer.")
    for e in embeddings:
        d = ranks[f"plain_{e}"] - ranks[f"trained_{e}"]  # positive = training moved it up
        if np.abs(d).max() < 20:
            md += ["", f"Training barely moved any {NAMES.get(e, e)} group: the largest change is "
                       f"{np.abs(d).max():.0f} ranks out of 1,820."]
            continue
        md += ["", f"Biggest rank changes from training, {NAMES.get(e, e)} (rank plain → trained):", ""]
        picks = [("moved up", i) for i in np.argsort(-d)[:5] if d[i] > 0] + \
                [("moved down", i) for i in np.argsort(d)[:5] if d[i] < 0]
        md += table(["", "Group", "Color", "Type", "Words", "Rank"],
                    [[k, rows[i]["group_name"], COLORS[rows[i]["level"]], rows[i]["type"] or "-", rows[i]["words"],
                      f"{ranks[f'plain_{e}'][i]:.0f} → {ranks[f'trained_{e}'][i]:.0f}"] for k, i in picks])

    # 7. training runs
    if runs:
        md += ["", "## 7. Training runs (validation puzzles)", "",
               "From train.py. Best epoch = the epoch whose model was kept (early stopping on validation top 10).", ""]
        rows7 = []
        for (e, hw), rs in sorted(runs.items()):
            epochs = [r["best_epoch"] for r in rs]
            rows7.append([NAMES.get(e, e), f"{hw:g}", len(rs), ", ".join(map(str, epochs)),
                          f"{np.mean([r['plain_val']['top10'] for r in rs]):.2f}",
                          f"{np.mean([r['val']['top10'] for r in rs]):.2f} ± {np.std([r['val']['top10'] for r in rs]):.2f}"])
            if max(epochs) <= 1:
                findings.append(f"**{NAMES.get(e, e)} (hard weight {hw:g}) barely trained:** every seed kept its "
                                f"epoch-{max(epochs)} model, so it is essentially plain similarity.")
        md += table(["Embedding", "Hard weight", "Seeds", "Best epoch per seed",
                     "Plain val top 10", "Trained val top 10 (± seeds)"], rows7)

    # figures
    fig_dir = os.path.join(args.out, "figures")
    figs = []
    if not args.no_plots:
        os.makedirs(fig_dir, exist_ok=True)
        plot_breakdown(rows, embeddings, lambda r: r["level"], range(4), [c.capitalize() for c in COLORS],
                       f"Real groups in the top {TOP}, by difficulty color (95 test puzzles)",
                       os.path.join(fig_dir, "h1_by_color"), rng)
        figs.append(("By difficulty color", "figures/h1_by_color.png"))
        if types:
            plot_breakdown(rows, embeddings, lambda r: r["type"], types,
                           [f"{t.replace('_', ' ')}\n(n={type_n[t]})" for t in types],
                           f"Real groups in the top {TOP}, by group type ({sum(1 for r in rows if r['type'])} tagged groups)",
                           os.path.join(fig_dir, "h1_by_type"), rng)
            figs.append(("By group type", "figures/h1_by_type.png"))

    header = ["# Hypothesis 1 benchmark: trained scorer vs. plain similarity", "",
              f"{len(dates)} test puzzles ({dates[0]} to {dates[-1]}), {len(rows)} real groups. "
              f"Generated by `benchmark_h1.py` from `{args.input}`.", "",
              "A **rank** is where a real group lands among the puzzle's 1,820 possible groups (1 = best, lower = better). "
              f"A group counts as **found** if its rank is {TOP} or better. "
              "Trained = hard weight 3, ranks averaged over 5 seeds.", "",
              "## Key findings", ""] + [f"- {f}" for f in findings]
    if figs:
        header += [""] + [f"![{t}]({p})" for t, p in figs]
    notes = ["", "## Notes", "",
             "- Trained ranks are averaged over seeds before counting the top 10, so these numbers can differ "
             "slightly from `evaluate_h1.py`, which counts the top 10 for each seed and then averages.",
             "- The ranks file has no game results (games won, groups found during play); those are printed only by "
             "`evaluate_h1.py`.",
             "- Bootstrap CIs use 10,000 resamples with a fixed seed; Wilcoxon uses the exact test when 25 or fewer "
             "puzzles differ."]
    text = "\n".join(header + [""] + md + notes) + "\n"

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "h1_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"wrote {path}" + (f" and {len(figs)} figures in {fig_dir}/" if figs else ""))


if __name__ == "__main__":
    main()
