# Paper

- `main.tex`: the paper. `references.bib`: references (check each against the publisher before submission).
- `figures/cmaa.pdf`: drawn by `python paper/make_figure.py`.
- `tables/*.tex`: generated from `results/` by `python paper/make_tables.py` (run from the repository root). Never edit them by hand.

Build (MiKTeX, installed with `winget install --id MiKTeX.MiKTeX`, package auto-install on): inside `paper/` run `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main`. Or upload this folder to Overleaf. `main.pdf` is the compiled draft.
