# Random Forest Method Notes

The random forest workflow uses morphology features derived from simulated JWST/CEERS-like images. The target label follows the Rose et al.-style merger definition: galaxies within +/-250 Myr of a major or minor merger are labeled as mergers.

## Model Variants

- Single-band random forest: one model per NIRCam filter.
- Strict six-band stack: only objects with clean morphology measurements in all six filters.
- Union six-band stack: all objects with at least one clean filter; missing band features are median-imputed.
- Union six-band stack with missingness: union stack plus explicit per-feature missing indicators and band availability features.

## Metrics

For imbalanced merger classification, precision, recall, F1, F-beta, and PR-AUC are more informative than raw accuracy.

Recommended reporting:

- `default_0p5`: fixed 0.5 probability threshold.
- `f1_opt`: threshold chosen on CV to maximize merger-class F1.
- `f3_constrained`: recall-heavy threshold with a precision floor when available.
- PR-AUC: threshold-independent summary of precision-recall behavior.

The professor-facing analysis should use saved RF probabilities and sweep thresholds rather than only reporting the labels emitted at one threshold. Thresholds should be selected on CV and then evaluated once on test.

## Current Direction

The current random forest branch includes a standalone precision-recall analysis workflow:

```bash
PYTHONPATH=src python -m galaxy_merger.random_forest.precision_recall_analysis
```

This produces threshold sweeps, operating-point tables, recommended operating points, and PR-curve plots under `results/random_forest/precision_recall_analysis/`.

The next model-development step is to compare tabular model families using the same split and precision-recall operating-point logic.
