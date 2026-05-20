import os
import numpy as np
import pandas as pd
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.nddata import Cutout2D


# =========================
# CONFIG
# =========================
ROOT = Path.cwd()
MOSAIC_FITS = ROOT / "dataset/pipeline/1-Mosaics/Mosaics/F277W_CEERS_Science.fits"
CATALOG_CSV = ROOT / "dataset/pipeline/1-Mosaics/Mosaics/simNIRCam.csv"

COLD_SEG_FITS = ROOT / "dataset/pipeline/4-Segmentation-hotcold/cold/F277W_cold_seg.fits"
HOT_SEG_FITS = ROOT / "dataset/pipeline/4-Segmentation-hotcold/hot/F277W_hot_seg.fits"

OUTDIR = ROOT / "dataset/pipeline/5-Statmorph/F277W"
os.makedirs(OUTDIR, exist_ok=True)

ZMIN = 3.0
ZMAX = 5.0
CUTOUT_SIZE_PIX = 128   # 128 px ~ 4 arcsec at 0.031"/pix
MAX_N = None            # set to e.g. 200 for testing


# =========================
# HELPERS
# =========================
def extract_cutout(data, wcs, ra, dec, size_pix, fill_value=None):
    sc = SkyCoord(ra * u.deg, dec * u.deg)

    if fill_value is None:
        fill_value = 0 if np.issubdtype(np.asarray(data).dtype, np.integer) else np.nan

    return Cutout2D(
        data,
        sc,
        (size_pix, size_pix),
        wcs=wcs,
        mode="partial",
        fill_value=fill_value
    )


def get_center_pixel(cutout_wcs, ra, dec):
    x0, y0 = cutout_wcs.wcs_world2pix([[ra, dec]], 1)[0]
    return x0, y0, int(round(x0)), int(round(y0))


def get_center_label(seg_cut_data, cutout_wcs, ra, dec):
    _, _, cx, cy = get_center_pixel(cutout_wcs, ra, dec)

    if 0 <= cy < seg_cut_data.shape[0] and 0 <= cx < seg_cut_data.shape[1]:
        return int(np.nan_to_num(seg_cut_data, nan=0)[cy, cx])
    return 0


def make_binary_mask(seg_cut_data, label):
    seg = np.nan_to_num(seg_cut_data, nan=0)
    return (seg == label).astype(np.uint8)


def write_fits(path, data, header=None):
    hdu = fits.PrimaryHDU(data=data, header=header)
    hdu.writeto(path, overwrite=True)


# =========================
# MAIN
# =========================
def main():
    df = pd.read_csv(CATALOG_CSV)
    df = df.query("@ZMIN <= redshift <= @ZMAX").reset_index(drop=True)

    if MAX_N is not None:
        df = df.iloc[:MAX_N].copy()

    with fits.open(MOSAIC_FITS, memmap=True) as hdul:
        img = hdul[0].data.astype(np.float32)
        img_hdr = hdul[0].header
        img_wcs = WCS(img_hdr)

    with fits.open(COLD_SEG_FITS, memmap=True) as hdul:
        cold_seg = hdul[0].data
        cold_hdr = hdul[0].header
        cold_wcs = WCS(cold_hdr)

    with fits.open(HOT_SEG_FITS, memmap=True) as hdul:
        hot_seg = hdul[0].data
        hot_hdr = hdul[0].header
        hot_wcs = WCS(hot_hdr)

    rows = []
    kept = 0

    for i, row in df.iterrows():
        ra = float(row["ra"])
        dec = float(row["dec"])
        z = float(row["redshift"])
        subhalo = int(row["subhalo"])
        snapshot = int(row["snapshot"])

        # Extract cutouts
        img_cut = extract_cutout(img, img_wcs, ra, dec, CUTOUT_SIZE_PIX, fill_value=np.nan)
        cold_cut = extract_cutout(cold_seg, cold_wcs, ra, dec, CUTOUT_SIZE_PIX, fill_value=0)
        hot_cut = extract_cutout(hot_seg, hot_wcs, ra, dec, CUTOUT_SIZE_PIX, fill_value=0)

        # Label under target center
        cold_label = get_center_label(cold_cut.data, img_cut.wcs, ra, dec)
        hot_label = get_center_label(hot_cut.data, img_cut.wcs, ra, dec)

        # Prefer cold if available, else hot
        if cold_label > 0:
            chosen_source = "cold"
            chosen_label = cold_label
            seg_cut_data = cold_cut.data
        elif hot_label > 0:
            chosen_source = "hot"
            chosen_label = hot_label
            seg_cut_data = hot_cut.data
        else:
            chosen_source = "none"
            chosen_label = 0
            seg_cut_data = hot_cut.data  # placeholder only

        center_in_cold = int(cold_label > 0)
        center_in_hot = int(hot_label > 0)
        center_in_either = int((cold_label > 0) or (hot_label > 0))

        # Save only usable targets
        if chosen_label > 0:
            target_mask = make_binary_mask(seg_cut_data, chosen_label)

            obj_dir = os.path.join(
                OUTDIR,
                f"obj_{i:05d}_snap{snapshot}_sub{subhalo}_z{z:.3f}"
            )
            os.makedirs(obj_dir, exist_ok=True)

            # image cutout
            img_header = img_cut.wcs.to_header()
            img_header["REDSHIFT"] = z
            img_header["SUBHALO"] = subhalo
            img_header["SNAP"] = snapshot
            img_header["SRCSEG"] = chosen_source
            img_header["SEGLAB"] = chosen_label
            write_fits(
                os.path.join(obj_dir, "image_cutout.fits"),
                img_cut.data.astype(np.float32),
                img_header
            )

            # chosen segmentation cutout
            seg_header = img_cut.wcs.to_header()
            seg_header["REDSHIFT"] = z
            seg_header["SUBHALO"] = subhalo
            seg_header["SNAP"] = snapshot
            seg_header["SRCSEG"] = chosen_source
            seg_header["SEGLAB"] = chosen_label
            write_fits(
                os.path.join(obj_dir, "seg_cutout.fits"),
                seg_cut_data.astype(np.int32),
                seg_header
            )

            # binary target mask
            mask_header = img_cut.wcs.to_header()
            mask_header["REDSHIFT"] = z
            mask_header["SUBHALO"] = subhalo
            mask_header["SNAP"] = snapshot
            mask_header["SRCSEG"] = chosen_source
            mask_header["SEGLAB"] = chosen_label
            write_fits(
                os.path.join(obj_dir, "target_mask.fits"),
                target_mask.astype(np.uint8),
                mask_header
            )

            kept += 1

        rows.append({
            "i": i,
            "subhalo": subhalo,
            "snapshot": snapshot,
            "redshift": z,
            "ra": ra,
            "dec": dec,
            "center_in_cold": center_in_cold,
            "center_in_hot": center_in_hot,
            "center_in_either": center_in_either,
            "cold_label": cold_label,
            "hot_label": hot_label,
            "chosen_source": chosen_source,
            "chosen_label": chosen_label,
            "saved": int(chosen_label > 0),
        })

        if (i + 1) % 500 == 0:
            print(f"{i+1}/{len(df)} processed | saved={kept}")

    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(OUTDIR, "statmorph_prep_index_z3to5.csv")
    out_df.to_csv(out_csv, index=False)

    print(f"\nDone. processed={len(df)} saved={kept}")
    print("Index CSV:", out_csv)


if __name__ == "__main__":
    main()
