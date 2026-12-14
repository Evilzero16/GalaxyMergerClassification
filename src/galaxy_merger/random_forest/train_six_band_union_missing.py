import argparse
import importlib.util
from pathlib import Path


ROOT = Path.cwd()
UNION_SCRIPT = Path(__file__).with_name("train_six_band_union.py")
OUT_DIR = ROOT / "results/random_forest/six_band_union_missing"
BANDS = ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]


def load_union_module():
    spec = importlib.util.spec_from_file_location("six_band_union", UNION_SCRIPT)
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


def add_missingness_features(df, morphology_features):
    out = df.copy()
    added_features = []

    for feature in morphology_features:
        indicator = f"{feature}_is_missing"
        out[indicator] = out[feature].isna().astype(int)
        added_features.append(indicator)

    band_available_cols = []
    for band in BANDS:
        band_features = [c for c in morphology_features if c.startswith(f"{band}_")]
        available_col = f"{band}_available"
        count_col = f"{band}_valid_feature_count"
        out[available_col] = out[band_features].notna().any(axis=1).astype(int)
        out[count_col] = out[band_features].notna().sum(axis=1)
        band_available_cols.append(available_col)
        added_features.extend([available_col, count_col])

    out["n_bands_available"] = out[band_available_cols].sum(axis=1)
    added_features.append("n_bands_available")

    return out, morphology_features + added_features


def main():
    args = parse_args()
    union = load_union_module()
    rf = union.load_rf_module()

    stacked, morphology_features = union.build_union_table(rf)
    stacked, feature_cols = add_missingness_features(stacked, morphology_features)

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    stacked.to_csv(OUT_DIR / "six_band_union_missing_training_table.csv", index=False)

    rf.FEATURE_COLS[:] = feature_cols
    labeled = rf.make_rose_label(stacked)

    print("===== Running six-band union-stacked RF with missingness features =====")
    print(f"rows = {len(labeled)}")
    print(f"morphology features = {len(morphology_features)}")
    print(f"total features = {len(feature_cols)}")
    print(f"output = {OUT_DIR}")
    print(f"morphology missing fraction = {labeled[morphology_features].isna().mean().mean():.4f}")

    for bin_name, zmin, zmax in rf.REDSHIFT_BINS:
        rf.run_one_bin(labeled, bin_name, zmin, zmax, str(OUT_DIR), args)


if __name__ == "__main__":
    main()
