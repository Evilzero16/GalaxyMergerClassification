# Galaxy Merger Classification

This repository tracks experiments for classifying galaxy mergers in simulated JWST/CEERS-like data. The project currently focuses on:

- preprocessing simulated image products into morphology tables;
- random forest classifiers using statmorph-style morphology features;
- DeepMerge/CNN experiments for image-based merger classification.

The public branch structure is intentionally split by workflow:

- `main`: project overview, shared documentation, environment notes.
- `c/preprocessing-pipeline`: preprocessing and morphology table construction.
- `c/random-forest`: random forest experiments and lightweight benchmark summaries.
- `c/deepmerge-cnn`: reserved for DeepMerge/CNN work.

Large raw data, FITS files, trained models, full prediction tables, and generated image artifacts are not committed. They should be stored externally and referenced from documentation when needed.

## Repository Layout

```text
docs/
  methodology/        Method notes and comparisons.
  weekly-progress/   Weekly research progress logs.
src/
  galaxy_merger/     Reproducible project code.
configs/             Lightweight run configuration files.
results/             Small summary tables only.
```

## Current Focus

The current active work is the random forest morphology model:

- single-band random forests;
- strict six-band stacked random forest;
- union six-band stacked random forest;
- union six-band stack with missingness indicators;
- precision-recall operating point analysis for imbalanced merger classification.

Run the full random-forest precision-recall analysis after RF prediction files exist:

```bash
PYTHONPATH=src python -m galaxy_merger.random_forest.precision_recall_analysis
```

The analysis writes threshold sweeps, CV-selected operating points evaluated on test, recommended operating points, and PR plots under `results/random_forest/precision_recall_analysis/`.
