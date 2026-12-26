# Paper

- `main.tex`: the paper. `references.bib`: references (check each against the publisher before submission).
- `figures/cmaa.pdf`: drawn by `python paper/make_figure.py`.
- `tables/*.tex`: generated from `results/` by `python paper/make_tables.py` (run from the repository root). Never edit them by hand.

Build: upload this folder to Overleaf, or with a local TeX installation run `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main` inside `paper/`.
