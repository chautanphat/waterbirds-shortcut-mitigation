# Who Gets the Weight?

This is the anonymous English manuscript and its standalone supplement. Both use the LNCS document class. Conference-specific limits have not been applied.

## Building in Overleaf

Upload the ZIP as a new project. Choose main.tex as the main document, select XeLaTeX, and compile with BibTeX. Choose supplement.tex as the main document to compile the separate supplement. Both files import layout.tex. Keep the figures and tables directories in place. No shell escape or Python installation is needed.

## Editing

The introduction, method, design, results and discussion are separate files. Update the title and author macros in layout.tex for an attributed version. Supplement sections are in supplement.tex, checks.tex and history.tex. The tables directory holds generated numerical rows. The separate analysis archive contains the source data, verification code and figure scripts.

The bundled llncs.cls and splncs04.bst files are supplied unchanged from the prior project and retain their original notices. Use the conference-provided files if a venue requires another version.
