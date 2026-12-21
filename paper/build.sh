#!/bin/sh
# Build the IEEE Access manuscript without cluttering the paper/ root with
# template support files or LaTeX intermediates.
set -e
cd "$(dirname "$0")"
export TEXINPUTS="access_template//:${TEXINPUTS:-}"
export TEXFONTS="access_template//:${TEXFONTS:-}"
export BSTINPUTS="access_template//:${BSTINPUTS:-}"
export BIBINPUTS=".:${BIBINPUTS:-}"
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
rm -f main.aux main.log main.out main.blg main.bbl
echo "built $(pwd)/main.pdf"
