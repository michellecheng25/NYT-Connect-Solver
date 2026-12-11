"""
Small helpers for writing benchmark summaries as Markdown, shared by the
benchmark_*.py scripts.
"""
import numpy as np

# light-mode chart colors: categorical slots in a fixed, colorblind-checked order
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def pct(x):
    """share of True values (or mean of 0/1 values) as a whole percent"""
    return f"{100 * np.mean(x):.0f}%"


def ci_text(m, lo, hi, digits=2, sign=""):
    """'mean [lo, hi]'; sign='+' always shows the sign (for differences)"""
    return f"{m:{sign}.{digits}f} [{lo:{sign}.{digits}f}, {hi:{sign}.{digits}f}]"


def p_text(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def p_eq(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def table(header, rows):
    """Markdown table lines"""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def chart_style(plt):
    """recessive axes and grid, text in text inks"""
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT_MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED, "text.color": TEXT})


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chart_style(plt)
    return plt


def _tidy(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)


def _save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)


def metric_panels(entities, labels, colors, data, metrics, ci, stem, title, note):
    """
    one panel per metric (each with its own scale), one bar per entity with a 95% CI.
    data[entity][metric] = per-puzzle values; metrics = [(key, panel title, kind)];
    kind 'pct' shows 0/1 values as percents; ci(values) -> (mean, lo, hi).
    """
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 2.9))
    for ax, (key, panel, kind) in zip(np.atleast_1d(axes), metrics):
        scale = 100 if kind == "pct" else 1
        for i, e in enumerate(entities):
            mean, lo, hi = (scale * v for v in ci(data[e][key]))
            ax.bar(i, mean, 0.6, color=colors[e], zorder=2)
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt="none", ecolor=TEXT,
                        elinewidth=0.8, capsize=3, zorder=3)
        ax.set_title(panel, fontsize=9)
        ax.set_xticks(range(len(entities)), [labels[e] for e in entities])
        _tidy(ax)
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.005, note, ha="center", fontsize=7, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, stem)
    plt.close(fig)


def count_bars(entities, labels, colors, values, max_value, xlabel, stem, title):
    """grouped bars: how many puzzles each entity got each value 0..max_value on"""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    w = 0.8 / len(entities)
    for i, e in enumerate(entities):
        counts = np.bincount(np.asarray(values[e]).astype(int), minlength=max_value + 1)
        ax.bar(np.arange(max_value + 1) + (i - (len(entities) - 1) / 2) * w, counts, w - 0.02,
               color=colors[e], label=labels[e], zorder=2)
    ax.set_xticks(range(max_value + 1))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Puzzles")
    _tidy(ax)
    ax.legend(frameon=False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    _save(fig, stem)
    plt.close(fig)
