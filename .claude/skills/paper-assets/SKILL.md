---
name: paper-assets
description: Generate LaTeX tables and PDF figures from a run directory, reproducibly.
disable-model-invocation: true
---
Run directory: $ARGUMENTS
Create or update scripts/make_paper_assets.py to read only files under that run and write LaTeX tables to paper/tables/ and PDF figures to paper/figures/. No manually typed numbers. Include the colour baseline in the main table and mean +/- std over folds. Run it and list the files produced.
