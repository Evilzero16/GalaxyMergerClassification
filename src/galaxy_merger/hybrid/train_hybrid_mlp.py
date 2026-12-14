from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from galaxy_merger.hybrid import morphology as morph


ROOT = Path.cwd()
DEFAULT_EMBEDDINGS = ROOT / "dataset/pipeline/12-Hybrid-MLP/cnn_embeddings/cnn_embeddings.csv"
DEFAULT_OUT = ROOT / "dataset/pipeline/12-Hybrid-MLP"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train point-5 MLP on concatenated normalized morphology + CNN embeddings."
    )
    parser.add_argument(
        "--morph-feature-set",
        choices=(
            "proposal_5",
            "extended_12",
            "all_rose",
            "proposal_5_six_band",
            "extended_12_six_band",
            "all_rose_six_band",
        ),
        default="all_rose",
        help="Morphology feature table to concatenate with CNN embeddings.",
    )
    parser.add_argument("--band", default="F277W", help="Single-band morphology table band.")
    parser.add_argument("--embeddings-csv", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[128, 64, 32])
    parser.add_argument(
        "--preprocessing",
        choices=("zscore", "pca_whiten", "zca_whiten"),
        default="zscore",
        help="Feature preprocessing after train-median imputation and train z-scoring.",
    )
    parser.add_argument("--pca-variance", type=float, default=0.95)
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--whiten-eps", type=float, default=1e-5)
    parser.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-num", type=int, default=181)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--precision-floor", type=float, default=0.50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--include-redshift",
        action="store_true",
        help="Append continuous redshift as an input feature.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_hybrid_frame(args: argparse.Namespace, morph) -> tuple[pd.DataFrame, list[str], str]:
    if not args.embeddings_csv.exists():
        raise FileNotFoundError(
            f"Missing CNN embeddings: {args.embeddings_csv}. Run "
            "galaxy_merger.hybrid.extract_cnn_embeddings first."
        )

    morph_df, morph_cols, morph_run_name = morph.load_feature_table(args.morph_feature_set, args.band)
    morph_df = morph.make_rose_label(morph_df)
    embeddings = pd.read_csv(args.embeddings_csv)
    embedding_cols = [c for c in embeddings.columns if c.startswith("cnn_emb_")]
    if not embedding_cols:
        raise KeyError(f"No cnn_emb_* columns found in {args.embeddings_csv}")

    keep_embedding_cols = ["subhalo", "snapshot", "bin_name", "split", "cnn_logit", "cnn_pred_prob", *embedding_cols]
    embeddings = embeddings[keep_embedding_cols].copy()
    frame = morph_df.merge(
        embeddings,
        on=["subhalo", "snapshot"],
        how="inner",
        validate="one_to_one",
    )
    if frame.empty:
        raise RuntimeError("No rows matched between morphology table and CNN embeddings.")

    # Keep the shared split/bin assignments from embedding extraction.
    if "split" not in frame.columns:
        raise KeyError("Merged hybrid table is missing shared split assignments.")
    feature_cols = [*morph_cols, *embedding_cols]
    run_name = f"{morph_run_name}_cnn_embeddings"
    if args.include_redshift:
        if "redshift" not in frame.columns:
            raise KeyError("Cannot include redshift: hybrid frame is missing redshift")
        feature_cols = [*feature_cols, "redshift"]
        run_name = f"{run_name}_with_redshift"
    if args.preprocessing != "zscore":
        run_name = f"{run_name}_{args.preprocessing}"
    return frame, feature_cols, run_name


def main() -> None:
    args = parse_args()
    frame, feature_cols, run_name = build_hybrid_frame(args, morph)

    run_dir = args.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    morph.write_json(
        run_dir / "run_config.json",
        {
            "morph_feature_set": args.morph_feature_set,
            "band": args.band,
            "embeddings_csv": args.embeddings_csv,
            "feature_count": len(feature_cols),
            "morph_feature_count": len([c for c in feature_cols if not c.startswith("cnn_emb_")]),
            "cnn_embedding_count": len([c for c in feature_cols if c.startswith("cnn_emb_")]),
            "include_redshift": args.include_redshift,
            "feature_cols": feature_cols,
            "backend": morph.choose_backend(args.backend),
            "preprocessing": args.preprocessing,
            "pca_variance": args.pca_variance,
            "pca_components": args.pca_components,
            "whiten_eps": args.whiten_eps,
            "note": "Point 5: MLP on concatenated train-normalized morphology features and CNN embeddings.",
        },
    )

    if args.dry_run:
        print(f"Dry run complete: {run_dir}")
        print(f"rows={len(frame)} features={len(feature_cols)}")
        print(frame.groupby(["bin_name", "split"])["rose_merger_label"].agg(["count", "mean"]).to_string())
        return

    backend = morph.choose_backend(args.backend)
    for bin_name in [name for name, _, _ in morph.REDSHIFT_BINS]:
        bin_frame = frame[frame["bin_name"] == bin_name].copy().reset_index(drop=True)
        if bin_frame.empty:
            raise RuntimeError(f"No rows available for {bin_name}")
        print(f"\n===== Training {run_name} {bin_name} =====")
        print(bin_frame.groupby("split")["rose_merger_label"].agg(["count", "mean"]).to_string())
        if backend == "torch":
            morph.train_one_bin(bin_frame, feature_cols, run_dir / bin_name, args)
        else:
            morph.train_one_bin_numpy(bin_frame, feature_cols, run_dir / bin_name, args)


if __name__ == "__main__":
    main()
