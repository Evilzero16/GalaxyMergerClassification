# import os
# import glob
# import numpy as np
# import pandas as pd
#
# from astropy.io import fits
#
# import statmorph
#
# PREP_DIR = ROOT / "dataset/pipeline/5-Statmorph/F277W"
# INDEX_CSV = os.path.join(PREP_DIR, "statmorph_prep_index_z3to5.csv")
# OUT_CSV = os.path.join(PREP_DIR, "statmorph_features_F277W_z3to5.csv")
#
# MAX_N = None        # set to e.g. 200 for testing
# PRINT_EVERY = 200
#
#
#
# def robust_sky_sigma(image, mask):
#     """
#     Estimate sky noise from non-source pixels using MAD.
#     """
#     img = np.asarray(image, dtype=np.float32)
#     m = np.asarray(mask, dtype=bool)
#
#     sky = img[~m]
#     sky = sky[np.isfinite(sky)]
#
#     if len(sky) < 20:
#         return np.nan
#
#     med = np.median(sky)
#     mad = np.median(np.abs(sky - med))
#     sigma = 1.4826 * mad
#
#     return float(sigma)
#
#
# def parse_obj_dir_name(path):
#     """
#     obj_00000_snap17_sub12345_z3.210
#     """
#     base = os.path.basename(path)
#     out = {"obj_dir": base, "obj_index": None, "snapshot": None, "subhalo": None, "z_from_dir": None}
#
#     try:
#         parts = base.split("_")
#         out["obj_index"] = int(parts[1])
#         out["snapshot"] = int(parts[2].replace("snap", ""))
#         out["subhalo"] = int(parts[3].replace("sub", ""))
#         out["z_from_dir"] = float(parts[4].replace("z", ""))
#     except Exception:
#         pass
#
#     return out
#
#
# def get_gain_from_header(header, default=1.0):
#     if "GAIN" in header:
#         try:
#             return float(header["GAIN"])
#         except Exception:
#             pass
#     return float(default)
#
#
# def safe_get(attr, default=np.nan):
#     try:
#         v = attr
#         if v is None:
#             return default
#         return v
#     except Exception:
#         return default
#
#
#
# def main():
#     index_df = pd.read_csv(INDEX_CSV)
#     index_df = index_df[index_df["saved"] == 1].copy().reset_index(drop=True)
#
#     if MAX_N is not None:
#         index_df = index_df.iloc[:MAX_N].copy()
#
#     rows = []
#
#     for k, row in index_df.iterrows():
#         i = int(row["i"])
#         snapshot = int(row["snapshot"])
#         subhalo = int(row["subhalo"])
#         redshift = float(row["redshift"])
#         chosen_source = row["chosen_source"]
#         chosen_label = int(row["chosen_label"])
#
#         obj_pattern = os.path.join(PREP_DIR, f"obj_{i:05d}_snap{snapshot}_sub{subhalo}_z*")
#         matches = sorted(glob.glob(obj_pattern))
#
#         if len(matches) == 0:
#             rows.append({
#                 "i": i,
#                 "snapshot": snapshot,
#                 "subhalo": subhalo,
#                 "redshift": redshift,
#                 "chosen_source": chosen_source,
#                 "chosen_label": chosen_label,
#                 "success": 0,
#                 "error": "object directory not found"
#             })
#             continue
#
#         obj_dir = matches[0]
#         image_path = os.path.join(obj_dir, "image_cutout.fits")
#         mask_path = os.path.join(obj_dir, "target_mask.fits")
#
#         try:
#             with fits.open(image_path, memmap=True) as hdul:
#                 image = hdul[0].data.astype(np.float32)
#                 image_header = hdul[0].header
#
#             with fits.open(mask_path, memmap=True) as hdul:
#                 target_mask = hdul[0].data.astype(np.uint8)
#
#             image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
#             target_mask = (target_mask > 0).astype(np.int32)
#
#             if target_mask.sum() == 0:
#                 raise RuntimeError("empty target mask")
#
#             gain = get_gain_from_header(image_header, default=1.0)
#             sky_sigma = robust_sky_sigma(image, target_mask)
#
#             if not np.isfinite(sky_sigma) or sky_sigma <= 0:
#                 raise RuntimeError("invalid sky sigma")
#
#             # statmorph expects a labeled segmentation map, not just boolean
#             segmap = target_mask.astype(np.int32)
#
#             # weight map as 1/sigma^2 equivalent is not required here;
#             # for first pass we use gain + image + segmap only.
#             morph_list = statmorph.source_morphology(
#                 image,
#                 segmap,
#                 gain=gain
#             )
#
#             if len(morph_list) == 0:
#                 raise RuntimeError("statmorph returned no sources")
#
#             morph = morph_list[0]
#
#             rows.append({
#                 "i": i,
#                 "snapshot": snapshot,
#                 "subhalo": subhalo,
#                 "redshift": redshift,
#                 "chosen_source": chosen_source,
#                 "chosen_label": chosen_label,
#                 "obj_dir": obj_dir,
#                 "gain": gain,
#                 "sky_sigma": sky_sigma,
#
#                 "success": 1,
#                 "flag": safe_get(morph.flag, default=-1),
#                 "flag_sersic": safe_get(getattr(morph, "flag_sersic", np.nan)),
#
#                 "xc_centroid": safe_get(morph.xc_centroid),
#                 "yc_centroid": safe_get(morph.yc_centroid),
#
#                 "ellipticity_asymmetry": safe_get(getattr(morph, "ellipticity_asymmetry", np.nan)),
#                 "elongation_asymmetry": safe_get(getattr(morph, "elongation_asymmetry", np.nan)),
#                 "orientation_asymmetry": safe_get(getattr(morph, "orientation_asymmetry", np.nan)),
#
#                 "rpetro_circ": safe_get(getattr(morph, "rpetro_circ", np.nan)),
#                 "rpetro_ellip": safe_get(getattr(morph, "rpetro_ellip", np.nan)),
#                 "rhalf_circ": safe_get(getattr(morph, "rhalf_circ", np.nan)),
#                 "rhalf_ellip": safe_get(getattr(morph, "rhalf_ellip", np.nan)),
#
#                 "gini": safe_get(morph.gini),
#                 "m20": safe_get(morph.m20),
#                 "gini_m20_bulge": safe_get(getattr(morph, "gini_m20_bulge", np.nan)),
#                 "gini_m20_merger": safe_get(getattr(morph, "gini_m20_merger", np.nan)),
#
#                 "concentration": safe_get(morph.concentration),
#                 "asymmetry": safe_get(morph.asymmetry),
#                 "smoothness": safe_get(morph.smoothness),
#                 "multimode": safe_get(getattr(morph, "multimode", np.nan)),
#                 "intensity": safe_get(getattr(morph, "intensity", np.nan)),
#                 "deviation": safe_get(getattr(morph, "deviation", np.nan)),
#
#                 "sn_per_pixel": safe_get(getattr(morph, "sn_per_pixel", np.nan)),
#                 "label": safe_get(getattr(morph, "label", np.nan)),
#
#                 "sersic_amplitude": safe_get(getattr(morph, "sersic_amplitude", np.nan)),
#                 "sersic_rhalf": safe_get(getattr(morph, "sersic_rhalf", np.nan)),
#                 "sersic_n": safe_get(getattr(morph, "sersic_n", np.nan)),
#                 "sersic_xc": safe_get(getattr(morph, "sersic_xc", np.nan)),
#                 "sersic_yc": safe_get(getattr(morph, "sersic_yc", np.nan)),
#                 "sersic_ellip": safe_get(getattr(morph, "sersic_ellip", np.nan)),
#                 "sersic_theta": safe_get(getattr(morph, "sersic_theta", np.nan)),
#
#                 "error": ""
#             })
#
#         except Exception as e:
#             rows.append({
#                 "i": i,
#                 "snapshot": snapshot,
#                 "subhalo": subhalo,
#                 "redshift": redshift,
#                 "chosen_source": chosen_source,
#                 "chosen_label": chosen_label,
#                 "obj_dir": obj_dir,
#                 "success": 0,
#                 "error": str(e)
#             })
#
#         if (k + 1) % PRINT_EVERY == 0:
#             done = k + 1
#             ok = sum(r.get("success", 0) == 1 for r in rows)
#             print(f"{done}/{len(index_df)} processed | success={ok}")
#
#     out_df = pd.DataFrame(rows)
#     out_df.to_csv(OUT_CSV, index=False)
#
#     n_total = len(out_df)
#     n_ok = int((out_df["success"] == 1).sum())
#     print(f"\nDone. total={n_total} success={n_ok} frac={n_ok / max(n_total, 1):.4f}")
#     print("Wrote:", OUT_CSV)
#
#
# if __name__ == "__main__":
#     main()


import os
import glob
import argparse
import numpy as np
import pandas as pd
from astropy.io import fits
import statmorph
from pathlib import Path

DEFAULT_BANDS = ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]
ROOT = Path.cwd()

MASTER_INDEX_CSV = ROOT / "dataset/pipeline/5-Statmorph/F277W/statmorph_prep_index_z3to5.csv"
PREP_ROOT = ROOT / "dataset/pipeline/5-Statmorph"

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


def safe_get(attr, default=np.nan):
    try:
        v = attr
        if v is None:
            return default
        return v
    except Exception:
        return default


def run_one_band(band):
    prep_dir = os.path.join(PREP_ROOT, band)
    out_csv = os.path.join(prep_dir, f"statmorph_features_{band}_z3to5.csv")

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
        chosen_source = row["chosen_source"]
        chosen_label = int(row["chosen_label"])

        obj_pattern = os.path.join(prep_dir, f"obj_{i:05d}_snap{snapshot}_sub{subhalo}_z*")
        matches = sorted(glob.glob(obj_pattern))

        if len(matches) == 0:
            rows.append({
                "i": i,
                "snapshot": snapshot,
                "subhalo": subhalo,
                "redshift": redshift,
                "chosen_source": chosen_source,
                "chosen_label": chosen_label,
                "band": band,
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
                image_header = hdul[0].header

            with fits.open(mask_path, memmap=True) as hdul:
                target_mask = hdul[0].data.astype(np.uint8)

            image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
            target_mask = (target_mask > 0).astype(np.int32)

            if target_mask.sum() == 0:
                raise RuntimeError("empty target mask")

            gain = get_gain_from_header(image_header, default=1.0)
            sky_sigma = robust_sky_sigma(image, target_mask)

            if not np.isfinite(sky_sigma) or sky_sigma <= 0:
                raise RuntimeError("invalid sky sigma")

            segmap = target_mask.astype(np.int32)

            morph_list = statmorph.source_morphology(
                image,
                segmap,
                gain=gain
            )

            if len(morph_list) == 0:
                raise RuntimeError("statmorph returned no sources")

            morph = morph_list[0]

            rows.append({
                "i": i,
                "snapshot": snapshot,
                "subhalo": subhalo,
                "redshift": redshift,
                "chosen_source": chosen_source,
                "chosen_label": chosen_label,
                "band": band,
                "obj_dir": obj_dir,
                "gain": gain,
                "sky_sigma": sky_sigma,
                "success": 1,
                "flag": safe_get(morph.flag, default=-1),
                "flag_sersic": safe_get(getattr(morph, "flag_sersic", np.nan)),
                "xc_centroid": safe_get(morph.xc_centroid),
                "yc_centroid": safe_get(morph.yc_centroid),
                "ellipticity_asymmetry": safe_get(getattr(morph, "ellipticity_asymmetry", np.nan)),
                "elongation_asymmetry": safe_get(getattr(morph, "elongation_asymmetry", np.nan)),
                "orientation_asymmetry": safe_get(getattr(morph, "orientation_asymmetry", np.nan)),
                "rpetro_circ": safe_get(getattr(morph, "rpetro_circ", np.nan)),
                "rpetro_ellip": safe_get(getattr(morph, "rpetro_ellip", np.nan)),
                "rhalf_circ": safe_get(getattr(morph, "rhalf_circ", np.nan)),
                "rhalf_ellip": safe_get(getattr(morph, "rhalf_ellip", np.nan)),
                "gini": safe_get(morph.gini),
                "m20": safe_get(morph.m20),
                "gini_m20_bulge": safe_get(getattr(morph, "gini_m20_bulge", np.nan)),
                "gini_m20_merger": safe_get(getattr(morph, "gini_m20_merger", np.nan)),
                "concentration": safe_get(morph.concentration),
                "asymmetry": safe_get(morph.asymmetry),
                "smoothness": safe_get(morph.smoothness),
                "multimode": safe_get(getattr(morph, "multimode", np.nan)),
                "intensity": safe_get(getattr(morph, "intensity", np.nan)),
                "deviation": safe_get(getattr(morph, "deviation", np.nan)),
                "sn_per_pixel": safe_get(getattr(morph, "sn_per_pixel", np.nan)),
                "label": safe_get(getattr(morph, "label", np.nan)),
                "sersic_amplitude": safe_get(getattr(morph, "sersic_amplitude", np.nan)),
                "sersic_rhalf": safe_get(getattr(morph, "sersic_rhalf", np.nan)),
                "sersic_n": safe_get(getattr(morph, "sersic_n", np.nan)),
                "sersic_xc": safe_get(getattr(morph, "sersic_xc", np.nan)),
                "sersic_yc": safe_get(getattr(morph, "sersic_yc", np.nan)),
                "sersic_ellip": safe_get(getattr(morph, "sersic_ellip", np.nan)),
                "sersic_theta": safe_get(getattr(morph, "sersic_theta", np.nan)),
                "error": ""
            })

        except Exception as e:
            rows.append({
                "i": i,
                "snapshot": snapshot,
                "subhalo": subhalo,
                "redshift": redshift,
                "chosen_source": chosen_source,
                "chosen_label": chosen_label,
                "band": band,
                "obj_dir": obj_dir,
                "success": 0,
                "error": str(e)
            })

        if (k + 1) % PRINT_EVERY == 0:
            done = k + 1
            ok = sum(r.get("success", 0) == 1 for r in rows)
            print(f"{band}: {done}/{len(index_df)} processed | success={ok}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)

    n_total = len(out_df)
    n_ok = int((out_df["success"] == 1).sum())
    print(f"\n{band} done. total={n_total} success={n_ok} frac={n_ok / max(n_total, 1):.4f}")
    print("Wrote:", out_csv)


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
    os.system('say "Code completed proceed with morphology for morphology_qc and qc_cehck.py files next"')


if __name__ == "__main__":
    main()
