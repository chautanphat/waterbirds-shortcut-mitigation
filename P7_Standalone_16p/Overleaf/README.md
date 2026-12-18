# Who Gets the Weight?

Anonymous, self-contained LNCS article. The complete text, tables, figures, proofs and bibliography build from main.tex.

## Overleaf

Upload the entire source ZIP as a new project. Set main.tex as the main document. Choose XeLaTeX with BibTeX and compile. If a citation appears unresolved after an edit, recompile from scratch. All figures and table rows are local. No external data, scripts, Python installation or shell escape are required.

## Local build

Run the following commands from the directory containing main.tex.

    xelatex main.tex
    bibtex main
    xelatex main.tex
    xelatex main.tex

An alternative is a single Tectonic build. The reference PDF was checked with Tectonic. Font or template changes can affect line and page breaks.

## Source map

- layout.tex holds the document class, title and anonymous author information.
- introduction.tex contains the abstract, introduction and related work.
- method.tex contains the audit, both proofs and Algorithm 1.
- design.tex describes sampling, training, selection and uncertainty.
- results.tex includes the paired results and sensitivity checks.
- discussion.tex covers practical use, limitations and conclusions.
- tables contains the numerical rows, including the individual seed results and fixed-epoch analysis.
- figures contains the five vector graphics.
- references.bib, llncs.cls and splncs04.bst support the bibliography and layout. The original class and style notices are retained.

The project provides the article source. The project does not train models. The target conference has not been specified.
