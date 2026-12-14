# Speculative Decoding on One A100

[Read the eight-page research preprint](main.pdf) · [Study data](../artifacts/paired-decoding-v2/) · [Historical corrections](../artifacts/colab-archive/README.md)

The current version supersedes the [original exploratory manuscript](https://github.com/stelioszach03/speculative-decoding-benchmarks/blob/5bbbbe63ae760448bbc91158757633e923bcf3a0/paper/main.pdf). The historical speed ratios were arithmetically consistent. The old quality frontier, acceptance interpretation, seed description and nominal proposal-budget comparison required correction. Sections 2 and 5 separate mathematical correctness from implementation behavior. Section 6 treats the older Colab results separately.

## Build

From the repository root, use Python 3.11+ and a full TeX Live installation with latexmk, pdfLaTeX and BibTeX.

```sh
python3 scripts/verify_release.py
python3 scripts/paper_numbers.py --check
cd paper
latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex
```

The script without `--check` regenerates the LaTeX fragments in [generated](generated/). The discussion, diagnostic and historical paragraphs require review if the underlying evidence changes. The PDF is tracked as a convenience. TeX auxiliary files are ignored.
