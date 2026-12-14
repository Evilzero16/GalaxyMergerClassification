import argparse
import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path.cwd()
RF_SCRIPT = Path(__file__).with_name("train_single_band.py")
OUT_DIR = ROOT / "results/random_forest/six_band_union_stacked"
BANDS = ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]
JOIN_KEYS = ["subhalo", "snapshot"]
META_COLS = [
    "subhalo",
    "snapshot",
    "redshift",
    "mass",
    "sfr",
    "ra",
    "dec",
    "timesincelast_major",
    "timeuntilnext_major",
    "timesincelast_minor",
    "timeuntilnext_minor",
    "timesincelast_all",
    "timeuntilnext_all",
    "recent_major_merger",
    "upcoming_major_merger",
    "major_merger_label",
    "log_mass",
    "log_sfr",
]


def load_rf_module():
    spec = importlib.util.spec_from_file_location("single_band_rf", RF_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-trials", type=int, default=200)
    p.add_argument("--selection-objective", type=str, default="f3", choices=["f1", "f3"])
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--precision-floor", type=float, default=0.50)
    p.add_argument("--threshold-min", type=float, default=0.05)
    p.add_argument("--threshold-max", type=float, default=0.95)
    p.add_argument("--threshold-num", type=int, default=181)
    p.add_argument("--random-state", type=int, default=42)
    return p.parse_args()


def training_csv(band):
    return ROOT / f"dataset/pipeline/7-training_tables/{band}/training_table_{band}_morph_clean_strict.csv"


def qc_csv(band):
    return ROOT / f"dataset/pipeline/6-morphology_qc/{band}/statmorph_features_{band}_z3to5_clean_strict.csv"


def load_meta_table():
    parts = []
    for band in BANDS:
        df = pd.read_csv(training_csv(band))
        meta_cols = [c for c in META_COLS if c in df.columns]
        parts.append(df[meta_cols].copy())

    meta = pd.concat(parts, ignore_index=True)
    meta = meta.drop_duplicates(JOIN_KEYS, keep="first").reset_index(drop=True)
    return meta


def load_band_table(band, base_feature_cols, extra_qc_cols):
    df = pd.read_csv(training_csv(band))

    qpath = qc_csv(band)
    if qpath.exists():
        qc = pd.read_csv(qpath)
        available_extra = [c for c in JOIN_KEYS + extra_qc_cols if c in qc.columns]
        qc_small = qc[available_extra].drop_duplicates(JOIN_KEYS, keep="first")
        df = df.merge(qc_small, on=JOIN_KEYS, how="left")

    feature_cols = [c for c in base_feature_cols if c in df.columns]
    required = JOIN_KEYS + feature_cols
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{band} is missing required columns: {missing}")

    band_df = df[required].copy()
    band_df.rename(columns={c: f"{band}_{c}" for c in feature_cols}, inplace=True)
    return band_df, [f"{band}_{c}" for c in feature_cols]


def build_union_table(rf):
    base_feature_cols = list(rf.FEATURE_COLS)
    all_feature_cols = []
    stacked = load_meta_table()

    for band in BANDS:
        band_df, band_features = load_band_table(band, base_feature_cols, rf.EXTRA_QC_COLS)
        stacked = stacked.merge(band_df, on=JOIN_KEYS, how="left")
        all_feature_cols.extend(band_features)

    stacked = stacked.drop_duplicates(JOIN_KEYS, keep="first").reset_index(drop=True)
    return stacked, all_feature_cols


def main():
    args = parse_args()
    rf = load_rf_module()

    stacked, feature_cols = build_union_table(rf)
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    stacked.to_csv(OUT_DIR / "six_band_union_training_table.csv", index=False)

    rf.FEATURE_COLS[:] = feature_cols
    labeled = rf.make_rose_label(stacked)

    print("===== Running six-band union-stacked RF =====")
    print(f"rows = {len(labeled)}")
    print(f"features = {len(feature_cols)}")
    print(f"output = {OUT_DIR}")
    print(f"feature missing fraction = {labeled[feature_cols].isna().mean().mean():.4f}")

    for bin_name, zmin, zmax in rf.REDSHIFT_BINS:
        rf.run_one_bin(labeled, bin_name, zmin, zmax, str(OUT_DIR), args)


if __name__ == "__main__":
    main()
