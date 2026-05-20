import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

DEFAULT_BANDS = ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]

ROOT = Path.cwd()
SIM_CSV = ROOT / "dataset/pipeline/1-Mosaics/Mosaics/simNIRCam.csv"
MERGER_WINDOW_GYR = 0.5

feature_cols = [
    "gini", "m20", "concentration", "asymmetry", "smoothness",
    "sn_per_pixel", "rhalf_circ", "rhalf_ellip",
    "flag", "flag_sersic", "sersic_n",
    "chosen_source", "chosen_label"
]

id_cols = ["subhalo", "snapshot"]

def replace_sentinel_with_nan(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out.loc[out[c] == -1.0, c] = np.nan
    return out

def make_labels(df, window_gyr=0.5):
    out = df.copy()

    out["recent_major_merger"] = (
        out["timesincelast_major"].notna() &
        (out["timesincelast_major"] <= window_gyr)
    ).astype(int)

    out["upcoming_major_merger"] = (
        out["timeuntilnext_major"].notna() &
        (out["timeuntilnext_major"] <= window_gyr)
    ).astype(int)

    out["major_merger_label"] = (
        (out["recent_major_merger"] == 1) |
        (out["upcoming_major_merger"] == 1)
    ).astype(int)

    return out

def pick_first_existing(df, candidates, required=True):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of these columns found: {candidates}\nAvailable columns:\n{list(df.columns)}")
    return None

def print_duplicate_report(df, name):
    dup_mask = df.duplicated(["subhalo", "snapshot"], keep=False)
    n_dup_rows = int(dup_mask.sum())
    n_dup_keys = int(df.loc[dup_mask, ["subhalo", "snapshot"]].drop_duplicates().shape[0])

    print(f"\n{name}")
    print(f"rows = {len(df)}")
    print(f"duplicate rows by (subhalo,snapshot) = {n_dup_rows}")
    print(f"duplicate keys by (subhalo,snapshot) = {n_dup_keys}")

    if n_dup_rows > 0:
        vc = (
            df.groupby(["subhalo", "snapshot"])
              .size()
              .reset_index(name="n")
              .sort_values("n", ascending=False)
        )
        print("top duplicate keys:")
        print(vc[vc["n"] > 1].head(10).to_string(index=False))

def dedupe_sim(sim):
    before = len(sim)
    sim2 = sim.drop_duplicates(subset=["subhalo", "snapshot"], keep="first").copy()
    print(f"\ndedupe_sim: {before} -> {len(sim2)}")
    return sim2

def dedupe_morph(morph):
    m = morph.copy()

    if "chosen_source" not in m.columns:
        m["chosen_source"] = "unknown"

    m["source_rank"] = m["chosen_source"].map({"cold": 0, "hot": 1}).fillna(2)
    m["flag_rank"] = m["flag"].fillna(999)
    m["sn_rank"] = m["sn_per_pixel"].fillna(-np.inf)

    m = m.sort_values(
        by=["subhalo", "snapshot", "flag_rank", "source_rank", "sn_rank"],
        ascending=[True, True, True, True, False]
    )

    before = len(m)
    m2 = m.drop_duplicates(subset=["subhalo", "snapshot"], keep="first").copy()
    print(f"\ndedupe_morph: {before} -> {len(m2)}")

    return m2.drop(columns=["source_rank", "flag_rank", "sn_rank"], errors="ignore")

def run_one_band(band):
    morph_csv = ROOT / f"dataset/pipeline/6-morphology_qc/{band}/statmorph_features_{band}_z3to5_clean_strict.csv"
    outdir = ROOT / f"dataset/pipeline/7-training_tables/{band}"
    os.makedirs(outdir, exist_ok=True)

    sim = pd.read_csv(SIM_CSV)
    morph = pd.read_csv(morph_csv)

    print("sim columns:")
    print(list(sim.columns))

    mass_col = pick_first_existing(sim, ["mass", "stellar_mass", "mass_msun", "mstar", "stellar_mass_msun"])
    sfr_col = pick_first_existing(sim, ["sfr", "star_formation_rate", "sfr_msun_per_year"])

    sim = replace_sentinel_with_nan(sim, [
        "timesincelast_major", "timeuntilnext_major",
        "timesincelast_minor", "timeuntilnext_minor",
        "timesincelast_all", "timeuntilnext_all"
    ])

    sim = sim.query("3.0 <= redshift <= 5.0").copy()
    sim = make_labels(sim, window_gyr=MERGER_WINDOW_GYR)
    sim = sim.rename(columns={mass_col: "mass", sfr_col: "sfr"})

    keep_sim_cols = [
        "subhalo", "snapshot", "redshift", "mass", "sfr", "ra", "dec",
        "timesincelast_major", "timeuntilnext_major",
        "timesincelast_minor", "timeuntilnext_minor",
        "timesincelast_all", "timeuntilnext_all",
        "recent_major_merger", "upcoming_major_merger", "major_merger_label"
    ]
    sim_small = sim[keep_sim_cols].copy()

    morph_keep = [c for c in id_cols + feature_cols if c in morph.columns]
    morph_small = morph[morph_keep].copy()

    print(f"\n===== {band} =====")
    print_duplicate_report(sim_small, "SIM BEFORE DEDUPE")
    print_duplicate_report(morph_small, "MORPH BEFORE DEDUPE")

    sim_small = dedupe_sim(sim_small)
    morph_small = dedupe_morph(morph_small)

    print_duplicate_report(sim_small, "SIM AFTER DEDUPE")
    print_duplicate_report(morph_small, "MORPH AFTER DEDUPE")

    merged = sim_small.merge(
        morph_small,
        on=["subhalo", "snapshot"],
        how="inner"
    )

    merged["log_mass"] = np.log10(merged["mass"].clip(lower=1e-8))
    merged["log_sfr"] = np.log10(merged["sfr"].clip(lower=1e-8))

    out_csv = os.path.join(outdir, f"training_table_{band}_morph_clean_strict.csv")
    dup_sim_csv = os.path.join(outdir, "sim_duplicates_report.csv")
    dup_morph_csv = os.path.join(outdir, "morph_duplicates_report.csv")

    sim_dups = (
        sim[sim.duplicated(["subhalo", "snapshot"], keep=False)]
        .sort_values(["subhalo", "snapshot"])
        .copy()
    )
    morph_dups = (
        morph[morph.duplicated(["subhalo", "snapshot"], keep=False)]
        .sort_values(["subhalo", "snapshot"])
        .copy()
    )

    sim_dups.to_csv(dup_sim_csv, index=False)
    morph_dups.to_csv(dup_morph_csv, index=False)
    merged.to_csv(out_csv, index=False)

    print(f"\nN merged = {len(merged)}")
    print(f"merger frac = {merged['major_merger_label'].mean():.4f}")
    print(f"recent major frac = {merged['recent_major_merger'].mean():.4f}")
    print(f"upcoming major frac = {merged['upcoming_major_merger'].mean():.4f}")

    if "chosen_source" in merged.columns:
        print("\nchosen_source counts:")
        print(merged["chosen_source"].value_counts(dropna=False))

    print("\nWrote:")
    print(out_csv)
    print(dup_sim_csv)
    print(dup_morph_csv)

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
