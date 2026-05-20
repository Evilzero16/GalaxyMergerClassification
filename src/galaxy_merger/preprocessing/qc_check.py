
import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

DEFAULT_BANDS = ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]
ROOT = Path.cwd()

STRICT_FLAG_MAX = 0
LOOSE_FLAG_MAX = 1
SN_MIN = 0.1

bad_sentinels = {
    "m20": -99,
    "smoothness": -99,
}

core_cols = [
    "gini", "m20", "concentration", "asymmetry", "smoothness",
    "sn_per_pixel", "rhalf_circ", "rhalf_ellip",
    "flag", "flag_sersic", "sersic_n"
]

def remove_sentinels(df):
    out = df.copy()
    for col, val in bad_sentinels.items():
        if col in out.columns:
            out.loc[out[col] == val, col] = np.nan
    return out

def add_qc_columns(df):
    out = df.copy()

    out["valid_m20"] = out["m20"].notna().astype(int)
    out["valid_smoothness"] = out["smoothness"].notna().astype(int)
    out["valid_core"] = out[["gini", "m20", "concentration", "asymmetry", "smoothness"]].notna().all(axis=1).astype(int)

    out["good_flag_strict"] = (out["flag"] <= STRICT_FLAG_MAX).astype(int)
    out["good_flag_loose"] = (out["flag"] <= LOOSE_FLAG_MAX).astype(int)
    out["good_sn"] = (out["sn_per_pixel"] > SN_MIN).astype(int)

    out["clean_strict"] = (
        (out["flag"] <= STRICT_FLAG_MAX) &
        out["valid_core"].astype(bool) &
        (out["sn_per_pixel"] > SN_MIN)
    ).astype(int)

    out["clean_loose"] = (
        (out["flag"] <= LOOSE_FLAG_MAX) &
        out["valid_core"].astype(bool) &
        (out["sn_per_pixel"] > SN_MIN)
    ).astype(int)

    out["asym_negative"] = (out["asymmetry"] < 0).fillna(False).astype(int)
    out["smooth_negative"] = (out["smoothness"] < 0).fillna(False).astype(int)

    return out

def summary(df, name):
    print(f"\n{name}")
    print(f"N = {len(df)}")
    if len(df) == 0:
        return
    print(f"flag==0 frac      : {(df['flag'] == 0).mean():.4f}")
    print(f"flag<=1 frac      : {(df['flag'] <= 1).mean():.4f}")
    print(f"valid core frac   : {df['valid_core'].mean():.4f}")
    print(f"sn>{SN_MIN} frac  : {df['good_sn'].mean():.4f}")
    print(f"clean strict frac : {df['clean_strict'].mean():.4f}")
    print(f"clean loose frac  : {df['clean_loose'].mean():.4f}")
    print(f"asym<0 frac       : {df['asym_negative'].mean():.4f}")
    print(f"smooth<0 frac     : {df['smooth_negative'].mean():.4f}")

def run_one_band(band):
    in_csv = ROOT / f"dataset/pipeline/5-Statmorph/{band}/statmorph_features_{band}_z3to5.csv"
    outdir = ROOT / f"dataset/pipeline/6-morphology_qc/{band}"
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(in_csv)
    df = remove_sentinels(df)
    df = add_qc_columns(df)

    strict_df = df[df["clean_strict"] == 1].copy()
    loose_df = df[df["clean_loose"] == 1].copy()

    raw_out = os.path.join(outdir, f"statmorph_features_{band}_z3to5_qc.csv")
    strict_out = os.path.join(outdir, f"statmorph_features_{band}_z3to5_clean_strict.csv")
    loose_out = os.path.join(outdir, f"statmorph_features_{band}_z3to5_clean_loose.csv")
    summary_out = os.path.join(outdir, f"statmorph_features_{band}_z3to5_summary.csv")

    df.to_csv(raw_out, index=False)
    strict_df.to_csv(strict_out, index=False)
    loose_df.to_csv(loose_out, index=False)

    summary_df = pd.DataFrame([
        {
            "table": "raw_qc",
            "N": len(df),
            "flag_eq_0_frac": (df["flag"] == 0).mean(),
            "flag_le_1_frac": (df["flag"] <= 1).mean(),
            "valid_core_frac": df["valid_core"].mean(),
            "good_sn_frac": df["good_sn"].mean(),
            "clean_strict_frac": df["clean_strict"].mean(),
            "clean_loose_frac": df["clean_loose"].mean(),
            "asym_negative_frac": df["asym_negative"].mean(),
            "smooth_negative_frac": df["smooth_negative"].mean(),
        },
        {
            "table": "clean_strict",
            "N": len(strict_df),
            "flag_eq_0_frac": (strict_df["flag"] == 0).mean() if len(strict_df) else np.nan,
            "flag_le_1_frac": (strict_df["flag"] <= 1).mean() if len(strict_df) else np.nan,
            "valid_core_frac": strict_df["valid_core"].mean() if len(strict_df) else np.nan,
            "good_sn_frac": strict_df["good_sn"].mean() if len(strict_df) else np.nan,
            "clean_strict_frac": strict_df["clean_strict"].mean() if len(strict_df) else np.nan,
            "clean_loose_frac": strict_df["clean_loose"].mean() if len(strict_df) else np.nan,
            "asym_negative_frac": strict_df["asym_negative"].mean() if len(strict_df) else np.nan,
            "smooth_negative_frac": strict_df["smooth_negative"].mean() if len(strict_df) else np.nan,
        },
        {
            "table": "clean_loose",
            "N": len(loose_df),
            "flag_eq_0_frac": (loose_df["flag"] == 0).mean() if len(loose_df) else np.nan,
            "flag_le_1_frac": (loose_df["flag"] <= 1).mean() if len(loose_df) else np.nan,
            "valid_core_frac": loose_df["valid_core"].mean() if len(loose_df) else np.nan,
            "good_sn_frac": loose_df["good_sn"].mean() if len(loose_df) else np.nan,
            "clean_strict_frac": loose_df["clean_strict"].mean() if len(loose_df) else np.nan,
            "clean_loose_frac": loose_df["clean_loose"].mean() if len(loose_df) else np.nan,
            "asym_negative_frac": loose_df["asym_negative"].mean() if len(loose_df) else np.nan,
            "smooth_negative_frac": loose_df["smooth_negative"].mean() if len(loose_df) else np.nan,
        },
    ])
    summary_df.to_csv(summary_out, index=False)

    print(f"\n===== {band} =====")
    summary(df, "raw_qc")
    summary(strict_df, "clean_strict")
    summary(loose_df, "clean_loose")

    print("\nWrote:")
    print(raw_out)
    print(strict_out)
    print(loose_out)
    print(summary_out)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--band", type=str, default=None)
    p.add_argument("--bands", nargs="+", default=None)
    p.add_argument("--all", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()

    if args.all:
        bands = DEFAULT_BANDS
    elif args.bands:
        bands = args.bands
    elif args.band:
        bands = [args.band]
    else:
        raise ValueError("Use --band F150W or --bands F150W F200W or --all")

    for band in bands:
        run_one_band(band)

if __name__ == "__main__":
    main()
