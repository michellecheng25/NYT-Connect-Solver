# Final report

`main.tex` puts the report together; each course section is its own file in `sections/`, so each person edits only their own files and merges stay simple.

| File | Section | Owner |
|---|---|---|
| `sections/00_title.tex` | Title and authors | anyone |
| `sections/01_checklist.tex` | Checklist, GitHub and video links | anyone |
| `sections/02_problem.tex` | Problem description and goals | TBD |
| `sections/03_roles.tex` | Team member roles | everyone checks their row |
| `sections/04_related_work.tex` | Related work and knowledge gap | TBD |
| `sections/05_approach.tex` | Approach | Shamim (H1), Michelle (H2, H3) |
| `sections/06_experiments.tex` | Setup, experiments, results, charts | Shamim (H1), Michelle (H2, H3), Chris (setup, colors/types, plots) |
| `sections/07_discussion.tex` | Strengths and limitations | TBD |
| `sections/08_lessons.tex` | Lessons learned | everyone, own paragraph |
| `sections/09_challenges.tex` | Challenges and goals not achieved | everyone |
| `sections/10_tools_and_ai.tex` | External code, tools, generative AI | everyone checks |

The table of contents is built automatically. Unfinished spots show up in red as `[TODO: ...]`.

## Adding things
- **Figures:** save as PDF (`plt.savefig("report/figures/name.pdf")`), then `\includegraphics[width=0.8\textwidth]{name.pdf}`. There is a commented example in `06_experiments.tex`.
- **References:** paste BibTeX into `refs.bib` (Google Scholar → Cite → BibTeX), then cite with `\citep{key}`.

## Building the PDF

**Option A: VS Code**
1. Install LaTeX once: `brew install --cask mactex-no-gui` (large) or `brew install --cask basictex` (small; may need extra packages).
2. Install the **LaTeX Workshop** extension.
3. Open `report/main.tex` and save; the PDF builds next to it.

From a terminal instead:
```bash
cd report
latexmk -pdf main.tex
```

**Option B: Overleaf (just to view or build)**
Zip the `report/` folder, then on Overleaf: New Project → Upload Project. Edit in git, not on Overleaf, so the copies don't drift apart.
