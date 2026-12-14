"""Run the simulated galaxy merger workflows in a separate output directory."""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from galaxy_merger.deepmerge.config import BIN_CONFIGS, FILTERS

PIPELINE = Path("dataset/pipeline")
MOSAICS = PIPELINE / "1-Mosaics/Mosaics"
CUTOUTS = PIPELINE / "5-Statmorph"
TRAINING = PIPELINE / "7-training_tables"
CNN_CATALOG = PIPELINE / "10-CNN/deepmerge_catalog.csv"
SEGMENTATION_CONFIG = Path(__file__).resolve().parents[2] / "configs/preprocessing/source_extractor"
RF_MODULES = {
    "single": "train_single_band",
    "strict": "train_six_band_strict",
    "union": "train_six_band_union",
    "union-missing": "train_six_band_union_missing",
}


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    entries = parser.add_subparsers(dest="entry", required=True)
    for entry in ("preprocessing", "models", "all"):
        command = entries.add_parser(entry)
        command.add_argument("--work-dir", required=True, type=Path, help="Directory for generated files.")
        if entry != "models":
            command.add_argument("--inputs", required=True, type=Path, help="Directory containing mosaics, catalog, and segmentation maps.")
            command.add_argument(
                "--source-extractor", help="Run this Source Extractor executable to create hot/cold maps."
            )
        if entry != "preprocessing":
            command.add_argument("--models", choices=("rf", "cnn", "hybrid", "all"), default="all")
            command.add_argument("--rf-variant", choices=(*RF_MODULES, "all"), default="all")
            command.add_argument("--rf-trials", type=positive_int)
            command.add_argument("--hybrid-trials", type=positive_int)
            command.add_argument("--epochs", type=positive_int)
            command.add_argument("--device", default="cpu", help="PyTorch device, for example cpu, mps, or cuda.")
        command.add_argument("--plan", action="store_true", help="Print commands without running them.")
    return parser.parse_args()


def training_table(band: str) -> Path:
    return TRAINING / band / f"training_table_{band}_morph_clean_strict.csv"


def require_files(paths) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError("Missing required files:\n  " + "\n  ".join(missing))


def run_preprocessing(args: argparse.Namespace, run) -> None:
    inputs = args.inputs.resolve()
    filenames = [f"{band}_CEERS_Science.fits" for band in FILTERS]
    filenames.append("simNIRCam.csv")
    files = {inputs / name: args.work_dir / MOSAICS / name for name in filenames}
    segmentation = args.work_dir / PIPELINE / "4-Segmentation-hotcold"
    executable = None
    if args.source_extractor:
        found = shutil.which(args.source_extractor)
        if found:
            executable = str(Path(found).resolve())
        elif not args.plan:
            raise ValueError(f"Source Extractor executable not found: {args.source_extractor}")
    if not args.source_extractor:
        for mode in ("cold", "hot"):
            name = f"F277W_{mode}_seg.fits"
            files[inputs / name] = segmentation / mode / name

    if not args.plan:
        require_files(files)
        for source, target in files.items():
            if target.is_symlink() and target.resolve() == source.resolve():
                continue
            if os.path.lexists(target):
                raise ValueError(f"Input path already exists in work directory: {target}")
        for source, target in files.items():
            if not target.is_symlink():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source)

    if args.source_extractor:
        for mode in ("cold", "hot"):
            output = segmentation / mode
            if not args.plan:
                output.mkdir(parents=True, exist_ok=True)
                target = output / f"F277W_{mode}_seg.fits"
                if target.is_symlink():
                    raise ValueError(f"Refusing to replace linked segmentation input: {target}")
            command = [
                executable or args.source_extractor, str(inputs / "F277W_CEERS_Science.fits"),
                "-c", str(SEGMENTATION_CONFIG / f"{mode}.sex"),
                "-PARAMETERS_NAME", str(SEGMENTATION_CONFIG / "default.param"),
                "-FILTER_NAME", str(SEGMENTATION_CONFIG / "default.conv"),
                "-STARNNW_NAME", str(SEGMENTATION_CONFIG / "default.nnw"),
            ]
            execute(command, output, args.plan)

    for stage in ("label_extractor", "aligned_cutouts"):
        run(f"preprocessing.{stage}")
    for stage in ("run_statmorph", "qc_check", "morphology_qc"):
        run(f"preprocessing.{stage}", "--all")


def run_models(args: argparse.Namespace, run) -> None:
    base_table = training_table("F277W")
    variants = tuple(RF_MODULES) if args.rf_variant == "all" else (args.rf_variant,)
    if not args.plan:
        if args.models in ("all", "hybrid") or (args.models == "rf" and variants != ("single",)):
            require_files(args.work_dir / training_table(band) for band in FILTERS)
        else:
            require_files((args.work_dir / base_table,))
        if args.models in ("cnn", "hybrid", "all"):
            missing = [band for band in FILTERS if not (args.work_dir / CUTOUTS / band).is_dir()]
            if missing:
                raise ValueError("Missing cutout directories for " + ", ".join(missing))

    if args.models in ("rf", "all"):
        rf_trials = ["--n-trials", str(args.rf_trials)] if args.rf_trials else []
        for variant in variants:
            options = ["--band", "F277W"] if variant == "single" else []
            run(f"random_forest.{RF_MODULES[variant]}", *options, *rf_trials)
        run("random_forest.precision_recall_analysis")

    if args.models in ("cnn", "hybrid", "all"):
        run("deepmerge.build_catalog", "--base_csv", base_table)
    epochs = ["--max-epochs", str(args.epochs)] if args.epochs else []
    if args.models in ("cnn", "all"):
        # The standalone DeepMerge command uses underscores in its options.
        cnn_epochs = ["--max_epochs", str(args.epochs)] if args.epochs else []
        for bin_name in BIN_CONFIGS:
            run("deepmerge.train", "--catalog_csv", CNN_CATALOG, "--bin_name", bin_name,
                "--output_dir", Path("results/cnn") / bin_name, "--device", args.device, *cnn_epochs)

    if args.models in ("hybrid", "all"):
        hybrid = Path("results/hybrid")
        cnn_root = hybrid / "checkpoints"
        embeddings = hybrid / "embeddings"
        run("hybrid.prepare_splits")
        run("hybrid.train_shared_split_cnn", "--catalog-csv", CNN_CATALOG,
            "--output-root", cnn_root, "--device", args.device, *epochs)
        run("hybrid.extract_cnn_embeddings", "--catalog-csv", CNN_CATALOG,
            "--cnn-root", cnn_root, "--output-dir", embeddings,
            "--checkpoint-tag", "shared_split", "--device", args.device)
        embedding_arg = ["--embeddings-csv", embeddings / "cnn_embeddings.csv"]
        run("hybrid.train_hybrid_mlp", *embedding_arg, "--output-root", hybrid / "mlp",
            "--device", args.device, *epochs)
        hybrid_trials = ["--n-trials", str(args.hybrid_trials)] if args.hybrid_trials else []
        run("hybrid.train_hybrid_rf", *embedding_arg, "--output-root", hybrid / "rf", *hybrid_trials)


def execute(command: list[str], directory: Path, plan: bool) -> None:
    print(f"[{directory}] {shlex.join(command)}", flush=True)
    if not plan:
        subprocess.run(command, cwd=directory, check=True)


def main() -> None:
    args = parse_args()
    args.work_dir = args.work_dir.resolve()
    os.environ.setdefault("MPLBACKEND", "Agg")

    def run(module: str, *options) -> None:
        command = [sys.executable, "-m", f"galaxy_merger.{module}", *map(str, options)]
        execute(command, args.work_dir, args.plan)

    try:
        if args.entry in ("preprocessing", "all"):
            run_preprocessing(args, run)
        if args.entry in ("models", "all"):
            run_models(args, run)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
