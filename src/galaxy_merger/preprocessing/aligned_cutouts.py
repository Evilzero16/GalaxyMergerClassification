import os
import glob
import numpy as np
import pandas as pd

from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.nddata import Cutout2D

MASTER_PREP_DIR = "dataset/pipeline/5-Statmorph/F277W"
INDEX_CSV = os.path.join(MASTER_PREP_DIR, "statmorph_prep_index_z3to5.csv")

MOSAIC_DIR = "dataset/pipeline/1-Mosaics/Mosaics"
OUTROOT = "dataset/pipeline/5-Statmorph"

BANDS = ["F115W", "F150W", "F200W", "F356W", "F444W"]
CUTOUT_SIZE_PIX = 128
MAX_N = None

def extract_cutout(data, wcs, ra, dec, size_pix, fill_value=np.nan):
    sc = SkyCoord(ra * u.deg, dec * u.deg)
    return Cutout2D(
        data,
        sc,
        (size_pix, size_pix),
        wcs=wcs,
        mode="partial",
        fill_value=fill_value
    )

def write_fits(path, data, header=None):
    fits.PrimaryHDU(data=data, header=header).writeto(path, overwrite=True)

def main():
    index_df = pd.read_csv(INDEX_CSV)
    index_df = index_df[index_df["saved"] == 1].copy().reset_index(drop=True)

    if MAX_N is not None:
        index_df = index_df.iloc[:MAX_N].copy()

    mosaics = {}
    for band in BANDS:
        fits_path = os.path.join(MOSAIC_DIR, f"{band}_CEERS_Science.fits")
        with fits.open(fits_path, memmap=True) as hdul:
            mosaics[band] = {
                "data": hdul[0].data.astype(np.float32),
                "header": hdul[0].header.copy(),
                "wcs": WCS(hdul[0].header)
            }

    for band in BANDS:
        os.makedirs(os.path.join(OUTROOT, band), exist_ok=True)

    for k, row in index_df.iterrows():
        i = int(row["i"])
        snapshot = int(row["snapshot"])
        subhalo = int(row["subhalo"])
        z = float(row["redshift"])
        ra = float(row["ra"])
        dec = float(row["dec"])

        obj_name = f"obj_{i:05d}_snap{snapshot}_sub{subhalo}_z{z:.3f}"

        master_obj_dir = os.path.join(MASTER_PREP_DIR, obj_name)
        mask_path = os.path.join(master_obj_dir, "target_mask.fits")

        if not os.path.exists(mask_path):
            continue

        with fits.open(mask_path, memmap=True) as hdul:
            target_mask = hdul[0].data.astype(np.uint8)

        for band in BANDS:
            band_obj_dir = os.path.join(OUTROOT, band, obj_name)
            os.makedirs(band_obj_dir, exist_ok=True)

            cut = extract_cutout(
                mosaics[band]["data"],
                mosaics[band]["wcs"],
                ra,
                dec,
                CUTOUT_SIZE_PIX,
                fill_value=np.nan
            )

            hdr = cut.wcs.to_header()
            hdr["REDSHIFT"] = z
            hdr["SUBHALO"] = subhalo
            hdr["SNAP"] = snapshot
            hdr["BAND"] = band

            write_fits(
                os.path.join(band_obj_dir, "image_cutout.fits"),
                cut.data.astype(np.float32),
                hdr
            )

            write_fits(
                os.path.join(band_obj_dir, "target_mask.fits"),
                target_mask.astype(np.uint8),
                hdr
            )

        if (k + 1) % 500 == 0:
            print(f"{k+1}/{len(index_df)} objects done")

    print("Done.")

if __name__ == "__main__":
    main()