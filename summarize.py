"""
Print a table of all training runs saved by train.py.

    python summarize.py

Reads results/*.json and groups runs by embedding and hard weight,
showing the average ± spread across seeds next to the plain similarity baseline.
"""
import glob
import json
from collections import defaultdict
import numpy as np

METRICS = ["top1", "top10", "avg_rank"]


def main():
    runs = defaultdict(list)  # (embedding, hard weight) -> list of val scores
    plain = {}                # embedding -> plain similarity val scores
    for path in sorted(glob.glob("results/*.json")):
        with open(path) as f:
            r = json.load(f)
        s = r["settings"]
        runs[(s["embedding"], s["hard_weight"])].append(r["val"])
        plain[s["embedding"]] = r["plain_val"]

    if not runs:
        print("no results yet, run train.py first")
        return

    print(f"{'embedding':<12} {'scorer':<18} {'seeds':>5}   {'top1':>11}   {'top10 (/4)':>11}   {'avg rank':>9}")
    print("-" * 78)
    for emb in sorted(plain):
        p = plain[emb]
        print(f"{emb:<12} {'plain':<18} {'-':>5}   {p['top1']:>11.2f}   {p['top10']:>11.2f}   {p['avg_rank']:>9.0f}")

        for (e, hw), vals in sorted(runs.items(), key=lambda kv: -kv[0][1]):
            if e != emb:
                continue
            a = {m: np.array([v[m] for v in vals]) for m in METRICS}
            print(f"{'':<12} {f'trained (hw={hw:g})':<18} {len(vals):>5}   "
                  f"{a['top1'].mean():>5.2f} ± {a['top1'].std():.2f}   "
                  f"{a['top10'].mean():>5.2f} ± {a['top10'].std():.2f}   "
                  f"{a['avg_rank'].mean():>4.0f} ± {a['avg_rank'].std():<3.0f}")
        print()

    print("validation puzzles only. top1 = best group is real, top10 = real groups in top 10,")
    print("avg rank = average position of a real group out of 1820 (lower is better).")
    print("hw = extra weight on 'one away' groups. ± = spread across seeds.")


if __name__ == "__main__":
    main()
