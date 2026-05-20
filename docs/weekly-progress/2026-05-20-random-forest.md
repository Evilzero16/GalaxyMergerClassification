# Weekly Progress: Random Forest - 2026-05-20

## Goal

Improve Rose et al.-style random forest merger classification using morphology features.

## Completed

- Added strict six-band stacked random forest.
- Added union six-band stacked random forest.
- Added union six-band stacked random forest with missingness and band-coverage features.
- Compared stacked variants against existing single-band random forest results.

## Results

| Model | z3.0-3.5 F1 | z3.5-4.0 F1 | z4.0-5.0 F1 |
|---|---:|---:|---:|
| Strict six-band stack | 0.474 | 0.563 | 0.626 |
| Union six-band stack | 0.500 | 0.540 | 0.673 |
| Union stack + missingness | 0.499 | 0.539 | 0.669 |

## Interpretation

The union six-band stack recovers more training data and improves the highest-redshift bin. Strict stacking is cleaner and performs better in the middle redshift bin. Missingness indicators were neutral to slightly worse in the current 50-trial benchmark.

## Next Steps

- Build a full precision-recall operating point report.
- Test a probability ensemble of per-band random forests.
- Compare Random Forest against ExtraTrees and gradient-boosted tabular models.

