# Galaxy Merger Classification

Train galaxy merger classifiers from simulated JWST/CEERS-like mosaics. The workflow builds morphology tables and six-band cutouts, then trains morphology random forests, an image CNN, and hybrid classifiers.

## Setup

Use Python 3.12. Install dependencies from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the simulation inputs in one directory. The filenames are case-sensitive.

| File | Contents |
| --- | --- |
| `F115W_CEERS_Science.fits`, `F150W_CEERS_Science.fits`, `F200W_CEERS_Science.fits`, `F277W_CEERS_Science.fits`, `F356W_CEERS_Science.fits`, `F444W_CEERS_Science.fits` | Six simulated science mosaics with FITS WCS headers |
| `simNIRCam.csv` | Matched simulation catalog with galaxy IDs, sky coordinates, redshift, mass, SFR, and major, minor, and all-merger timing columns |
| `F277W_cold_seg.fits`, `F277W_hot_seg.fits` | Archived F277W Source Extractor segmentation maps aligned to the F277W science mosaic |

The exact simulation input bundle is required for thesis-scale reproduction. Request it from the repository maintainer. Use the archived segmentation maps for the closest match to the original run. To regenerate them with the checked-in hot/cold configurations, install Source Extractor and pass `--source-extractor source-extractor` (or its local executable name) to either preprocessing entry point. The cutout stage applies the F277W target mask across the six bands.

## Run the workflows

```bash
# Run all stages.
./scripts/run_pipeline.sh --inputs /path/to/simulation-inputs --work-dir runs/reviewer

# Build cutouts and morphology tables.
./scripts/run_preprocessing.sh --inputs /path/to/simulation-inputs --work-dir runs/reviewer

# Train a selected model family from an existing preprocessing run.
./scripts/run_models.sh --work-dir runs/reviewer --models rf
./scripts/run_models.sh --work-dir runs/reviewer --models cnn --device cpu
./scripts/run_models.sh --work-dir runs/reviewer --models hybrid --device cpu
```

Use a fresh work directory when changing input data. Run `./scripts/run_pipeline.sh --help` for options. Use `--plan` to print the commands without opening inputs. Set `PYTHON` if the selected Python executable is outside your active environment.

| Output relative to the work directory | Contents |
| --- | --- |
| `dataset/pipeline/5-Statmorph/` | Masked cutouts and measured morphology |
| `dataset/pipeline/6-morphology_qc/` and `dataset/pipeline/7-training_tables/` | Quality cuts and joined training tables |
| `results/random_forest/` | F277W, strict six-band, six-band union, and union with missingness indicators by default, plus precision–recall analysis |
| `results/cnn/` | Standalone CNN checkpoints, predictions, and metrics for each redshift bin |
| `results/hybrid/` | Shared-split CNN checkpoints and embeddings, plus hybrid MLP and RF output |

To exercise the model code with reduced training budgets, use `--rf-trials 1 --hybrid-trials 1 --epochs 1`. The images and morphology tables still need enough positive and negative galaxies across redshift bins for training and evaluation. RF model selection uses validation data before test evaluation. The hybrid workflow builds or reuses grouped subhalo splits, trains its CNN on those splits, and joins CNN embeddings to morphology by subhalo and snapshot. See the [RF precision–recall methodology](docs/methodology/precision-recall-analysis.md) for threshold selection.

The packaged workflow covers simulated training and evaluation. Observed CEERS transfer and observed-label training are separate thesis experiments. The experimental PSF, noise, and background utilities under `src/galaxy_merger/preprocessing/` can be run separately when preparing input mosaics.

## License

The original pipeline source code, scripts, and software documentation are available under the [MIT License](LICENSE).

The thesis manuscript is distributed separately through RIT. Research data, catalogs, model weights, and third-party materials follow their applicable terms. This includes the bundled SExtractor defaults in `configs/preprocessing/source_extractor/`. See the [SExtractor project](https://github.com/astromatic/sextractor) for upstream licensing information.

## Repository history

`c/preprocessing-pipeline` and `c/random-forest` track the original workflow branches. `c/deepmerge-cnn` and `c/hybrid-models` mark the corresponding model integration commits.
