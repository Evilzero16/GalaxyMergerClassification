# Preprocessing Method Notes

The preprocessing branch should document and maintain the image-to-morphology pipeline. It should not commit raw image products or generated FITS data.

## Pipeline Stages

1. Input simulated galaxy catalog and image products.
2. Build or load JWST/CEERS-like mosaics.
3. Generate cutouts and PSF/noise products.
4. Build segmentation maps.
5. Run statmorph measurements.
6. Apply morphology QC and clean/strict filters.
7. Build training tables for machine learning experiments.

## Public Repository Rule

Commit source code, configs, documentation, and small summary CSVs. Do not commit raw FITS files, large cutout directories, trained models, or full generated prediction artifacts.

