import os
import glob
import numpy as np
import pandas as pd
from astropy.io import fits
import statmorph
from pathlib import Path

BAND = ["F150W", "F200W", "F356W", "F444W"]
ROOT = Path.cwd()

PREP_DIR = ROOT / f"dataset/pipeline/5-Statmorph/{BAND}"
MASTER_INDEX_CSV = ROOT / "dataset/pipeline/5-Statmorph/F277W/statmorph_prep_index_z3to5.csv"
OUT_CSV = os.path.join(PREP_DIR, f"statmorph_features_{BAND}_z3to5.csv")

MAX_N = None
PRINT_EVERY = 200

def robust_sky_sigma(image, mask):
    img = np.asarray(image, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)

    sky = img[~m]
    sky = sky[np.isfinite(sky)]

    if len(sky) < 20:
        return np.nan

    med = np.median(sky)
    mad = np.median(np.abs(sky - med))
    return float(1.4826 * mad)

def get_gain_from_header(header, default=1.0):
    if "GAIN" in header:
        try:
            return float(header["GAIN"])
        except Exception:
            pass
    return float(default)

def safe_get(x, default=np.nan):
    try:
        return default if x is None else x
    except Exception:
        return default

def main():
    index_df = pd.read_csv(MASTER_INDEX_CSV)
    index_df = index_df[index_df["saved"] == 1].copy().reset_index(drop=True)

    if MAX_N is not None:
        index_df = index_df.iloc[:MAX_N].copy()

    rows = []

    for k, row in index_df.iterrows():
        i = int(row["i"])
        snapshot = int(row["snapshot"])
        subhalo = int(row["subhalo"])
        redshift = float(row["redshift"])

        obj_pattern = os.path.join(PREP_DIR, f"obj_{i:05d}_snap{snapshot}_sub{subhalo}_z*")
        matches = sorted(glob.glob(obj_pattern))

        if len(matches) == 0:
            rows.append({
                "i": i,
                "snapshot": snapshot,
                "subhalo": subhalo,
                "redshift": redshift,
                "band": BAND,
                "success": 0,
                "error": "object directory not found"
            })
            continue

        obj_dir = matches[0]
        image_path = os.path.join(obj_dir, "image_cutout.fits")
        mask_path = os.path.join(obj_dir, "target_mask.fits")

        try:
            with fits.open(image_path, memmap=True) as hdul:
                image = hdul[0].data.astype(np.float32)
                header = hdul[0].header

            with fits.open(mask_path, memmap=True) as hdul:
                target_mask = (hdul[0].data > 0).astype(np.int32)

            image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)

            if target_mask.sum() == 0:
                raise RuntimeError("empty target mask")

            gain = get_gain_from_header(header, default=1.0)
            sky_sigma = robust_sky_sigma(image, target_mask)

            if not np.isfinite(sky_sigma) or sky_sigma <= 0:
                raise RuntimeError("invalid sky sigma")

            segmap = target_mask.astype(np.int32)
            morph = statmorph.source_morphology(image, segmap, gain=gain)[0]

            rows.append({
                "i": i,
                "snapshot": snapshot,
                "subhalo": subhalo,
                "redshift": redshift,
                "band": BAND,
                "success": 1,
                "flag": safe_get(morph.flag, -1),
                "gini": safe_get(morph.gini),
                "m20": safe_get(morph.m20),
                "concentration": safe_get(morph.concentration),
                "asymmetry": safe_get(morph.asymmetry),
                "smoothness": safe_get(morph.smoothness),
                "sn_per_pixel": safe_get(getattr(morph, "sn_per_pixel", np.nan)),
                "rhalf_circ": safe_get(getattr(morph, "rhalf_circ", np.nan)),
                "rhalf_ellip": safe_get(getattr(morph, "rhalf_ellip", np.nan)),
                "sersic_n": safe_get(getattr(morph, "sersic_n", np.nan)),
                "sky_sigma": sky_sigma,
                "error": ""
            })

        except Exception as e:
            rows.append({
                "i": i,
                "snapshot": snapshot,
                "subhalo": subhalo,
                "redshift": redshift,
                "band": BAND,
                "success": 0,
                "error": str(e)
            })

        if (k + 1) % PRINT_EVERY == 0:
            ok = sum(r.get("success", 0) == 1 for r in rows)
            print(f"{k+1}/{len(index_df)} processed | success={ok}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print("Wrote:", OUT_CSV)
    os.system('say "Statmorph Completed"')

if __name__ == "__main__":
    main()
