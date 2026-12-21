# Project Update

Timur Aisin @ MBZUAI, group meeting, 17 December 2026. Maximum 30 minutes.
Follow the slides skill and its writing rules. No speaker notes requested.

## Sources relative to the repository root

- README.md and methods/treerl/results/math500/ for reference scores.
- outputs/ for the original predictions, summaries, configs and timings.
- docs/agents/ta/knowledge/ for the conference response, data provenance and grading check.
- 49567_Is_Tree_RL_Losing_to_Sta.pdf, sections 3 and 4 and appendices A and D.
- methods/treerl/training/train-1.5b.sh and methods/treerl/inference/ for implementation details.

## Compiler: pdfLaTeX (Overleaf compatibility)

The deck also builds on Overleaf with **pdfLaTeX**:

- No `fontspec`, `unicode-math` or anything else that needs XeLaTeX or LuaLaTeX.
- `\usepackage[utf8]{inputenc}` and `\usepackage[T1]{fontenc}`; accented names must build under pdfLaTeX.
- Standard TeX Live packages only. Overleaf's TeX Live can be older than the local one.
- Figures as PDF or PNG (no EPS), with paths relative to the project root. All slide graphics are self-contained.

## Deck structure

Default Beamer theme, 16:9.

- [main.tex](main.tex) holds only the preamble (packages, `\fig...` crops, notation macros, title metadata) and
  one `\input` per part. Shared macros go here, not in the parts.
- [sections/](sections/) holds one file per part, numbered in slide order (`01-results` through `99-closing`). Each
  part starts with its `\section{...}` and contains only frames.
- Keep sources in TeX comments. Start with the results and end with tasks for next week.

## Plan

The user's plan, verbatim: which parts of the SOURCE the talk covers and in what order. The outline follows it.
Add, drop or reorder parts only when the user agrees.

> These slides should address the work I done , the mismatches we found and further steps.

## Notation

Use IID6 for six independent samples with voting and Tree6 for six tree paths with voting.
Use percentage points for differences in accuracy. All local timings are medians per question.

## Source limitations

- The 7B response omits exact checkpoint identities, token caps and aggregation details.
- The exploratory regrade kept the original winning answers. Clustering can also change.
- Local MATH-4.5K overlaps 123 training prompts. Actual exposure is unknown.
- The 7B TreeRL step 60 checkpoint differs from the paper's 7B TreePO policy.

## Build

Build locally: TeX Live is in `~/.local/texlive` (`$MYROOT/texlive` on the servers) and `latexmk` is on `PATH`.
Overleaf compatibility only limits which packages may be used; never leave the build to Overleaf. If `latexmk`
is missing, stop and say so.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex   # check a change
latexmk -pdf -pvc main.tex                                      # rebuild on every save
latexmk -c                                                      # remove auxiliary files
```

After a change, read `main.log` for errors and `Overfull \hbox` / `Overfull \vbox` warnings (content running
off the slide), then look at the rendered pages.

## Reviews

Every revision gets two read-only reviewers, run until both have nothing left to raise: one for theory and ML
(correctness against the source), one for style and wording (against the skill's writing rules, on the rendered
slides). Reviewer model: the host's own subagents.

## Content accuracy

Every claim, number, equation and figure must come from SOURCE. Check numbers against it before putting them
on a slide, record where each comes from in a TeX comment above the frame, and never invent results.

## Approved revision

> Lead with the reproduction results and shorten the background

9 slides after the requested removal of the title and references.
1. 1.5B reproduction
2. Local six-answer runs
3. 7B ranking reversal
4. Deadlines
5. Regrading
6. Training and validation
7. Data overlap
8. Proposed controlled comparison
9. Tasks for next week
