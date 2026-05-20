# Weekly Progress: Preprocessing - 2026-05-20

## Goal

Organize preprocessing steps for public documentation and branch separation.

## Completed

- Identified preprocessing stages: mosaics/cutouts, PSF/noise preparation, segmentation, statmorph measurement, morphology QC, and training-table construction.
- Planned a separate preprocessing branch to avoid mixing generated data products with source code.

## Results

No new preprocessing benchmark was run in this update.

## Interpretation

The public repository should commit scripts, configuration, and small QC summaries only. Raw FITS files, full cutouts, and large generated artifacts should remain external.

## Next Steps

- Move curated preprocessing scripts into `src/galaxy_merger/preprocessing/`.
- Add a preprocessing methodology note.
- Add small QC summary tables where useful.

