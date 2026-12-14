"""Create or validate the shared subhalo assignments used by the hybrid models."""

import argparse
from pathlib import Path

from galaxy_merger.hybrid import morphology


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    table, _ = morphology.load_single_band_table("F277W", morphology.PROPOSAL_FEATURES)
    table = morphology.make_rose_label(table)
    morphology.add_or_load_shared_splits(
        table, Path("dataset/pipeline/11-MLP-morphology"), args.seed
    )


if __name__ == "__main__":
    main()
