# Rose et al. Random Forest Comparison

Rose et al. use random forests trained on morphology measurements from simulated CEERS-like NIRCam images. The local implementation follows the same broad target definition but currently differs in feature coverage and data construction.

## Matched Elements

- Simulated JWST/CEERS-like setting.
- Major and minor merger labels.
- +/-250 Myr merger time window.
- Random forest-style tabular morphology classifier.
- Precision, recall, and F1 as key evaluation metrics.

## Key Differences

- Rose et al. use all six NIRCam filters simultaneously.
- Rose et al. include a broader morphology set, including residual-image measurements and additional Sersic information.
- The local workflow currently compares single-band, strict six-band, and union six-band feature stacks.
- The local workflow uses grouped splits by subhalo to reduce leakage risk.

## Current Interpretation

Six-band stacking is useful, but the strict all-band intersection reduces the sample size. Union stacking recovers sample size but introduces substantial missingness. Model selection should therefore be redshift-bin-specific until broader validation is complete.

