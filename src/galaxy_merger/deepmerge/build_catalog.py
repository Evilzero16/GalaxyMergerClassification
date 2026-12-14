from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from galaxy_merger.deepmerge.config import FILTERS

DIR_PATTERN = re.compile(r"snap(?P<snapshot>\d+)_sub(?P<subhalo>\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a DeepMerge CNN catalog by adding six image_cutout FITS paths."
    )
    parser.add_argument(
        "--base_csv",
        default="dataset/pipeline/8-Final_Stage/F277W/all_with_split.csv",
        help="Final-stage CSV containing labels, redshifts, S/N, and flag columns.",
    )
    parser.add_argument(
        "--statmorph_root",
        default="dataset/pipeline/5-Statmorph",
        help="Directory containing per-filter Statmorph folders.",
    )
    parser.add_argument(
        "--output_csv",
        default="dataset/pipeline/10-CNN/deepmerge_catalog.csv",
        help="Output CSV for deepmerge/train.py.",
    )
    return parser.parse_args()


def build_filter_path_map(filter_dir: Path) -> dict[tuple[int, int], str]:
    path_map: dict[tuple[int, int], str] = {}
    for object_dir in sorted(filter_dir.iterdir()):
        if not object_dir.is_dir():
            continue
        match = DIR_PATTERN.search(object_dir.name)
        if not match:
            continue
        image_path = object_dir / "image_cutout.fits"
        if not image_path.exists():
            continue
        key = (int(match.group("subhalo")), int(match.group("snapshot")))
        path_map.setdefault(key, str(image_path))
    return path_map


def build_catalog(base_csv: Path, statmorph_root: Path) -> pd.DataFrame:
    df = pd.read_csv(base_csv)
    if "subhalo" not in df.columns or "snapshot" not in df.columns:
        raise KeyError("Base CSV must contain subhalo and snapshot columns.")

    if {
        "timesincelast_major",
        "timeuntilnext_major",
        "timesincelast_minor",
        "timeuntilnext_minor",
    }.issubset(df.columns):
        recent_major = df["timesincelast_major"].between(0, 0.25)
        upcoming_major = df["timeuntilnext_major"].between(0, 0.25)
        recent_minor = df["timesincelast_minor"].between(0, 0.25)
        upcoming_minor = df["timeuntilnext_minor"].between(0, 0.25)
        df["rose_merger_label"] = (
            recent_major | upcoming_major | recent_minor | upcoming_minor
        ).astype(int)

    keys = list(zip(df["subhalo"].astype(int), df["snapshot"].astype(int), strict=True))
    for band in FILTERS:
        filter_dir = statmorph_root / band
        if not filter_dir.exists():
            raise FileNotFoundError(f"Missing Statmorph filter directory: {filter_dir}")
        path_map = build_filter_path_map(filter_dir)
        df[f"path_{band}"] = [path_map.get((subhalo, snapshot)) for subhalo, snapshot in keys]

    path_columns = [f"path_{band}" for band in FILTERS]
    df = df.dropna(subset=path_columns).reset_index(drop=True)
    if df.empty:
        raise ValueError("No catalog rows have cutouts in all six bands.")
    return df


def main() -> None:
    args = parse_args()
    output_csv = Path(args.output_csv)
    catalog = build_catalog(
        base_csv=Path(args.base_csv),
        statmorph_root=Path(args.statmorph_root),
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output_csv, index=False)
    print(f"Wrote {len(catalog)} rows to {output_csv}")


if __name__ == "__main__":
    main()
