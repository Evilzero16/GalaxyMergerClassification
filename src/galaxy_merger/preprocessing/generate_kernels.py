import os
import numpy as np
from astropy.io import fits
import stpsf

OUTDIR = "dataset/pipeline/2-Point_Spread_Function/psf_kernels"
os.makedirs(OUTDIR, exist_ok=True)

BANDS = ["F115W",
    "F150W",
    "F200W",
    "F277W",
    "F356W",
    "F444W"]

nc = stpsf.NIRCam()
nc.detector = "NRCA1"          # fixed choice for reproducibility
nc.pupil_mask = None           # typical imaging; keep simple unless you know you need a pupil mask

FOV_PIXELS = 129               # PSF stamp size (odd = centered)
OVERSAMPLE = 1

for b in BANDS:
    nc.filter = b
    hdul = nc.calc_psf(oversample=OVERSAMPLE, fov_pixels=FOV_PIXELS)

    psf = hdul[0].data.astype(np.float64)
    psf = np.nan_to_num(psf, nan=0.0, posinf=0.0, neginf=0.0)

    s = psf.sum()
    if s <= 0:
        raise RuntimeError(f"Bad PSF normalization for {b} (sum={s})")
    psf /= s

    out = os.path.join(OUTDIR, f"PSF_{b}_fov{FOV_PIXELS}_os{OVERSAMPLE}.fits")
    fits.PrimaryHDU(psf.astype(np.float32), header=hdul[0].header).writeto(out, overwrite=True)
    print("Wrote", out, "sum=", psf.sum())
