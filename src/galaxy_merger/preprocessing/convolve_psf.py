import os
import numpy as np
from astropy.io import fits
from astropy.convolution import convolve_fft

PRISTINE_DIR = "dataset/pipeline/1-Mosaics/Mosaics"
PSF_DIR = "dataset/pipeline/2-Point_Spread_Function/psf_kernels"
OUT_DIR = "dataset/pipeline/2-Point_Spread_Function/psf_filtered"
os.makedirs(OUT_DIR, exist_ok=True)

BANDS = ["F115W",
    "F150W",
    "F200W",
    "F277W",
    "F356W",
    "F444W"]
FOV_PIXELS, OVERSAMPLE = 129, 1

def load_psf(band):
    path = os.path.join(PSF_DIR, f"PSF_{band}_fov{FOV_PIXELS}_os{OVERSAMPLE}.fits")
    k = fits.getdata(path).astype(np.float32)
    k = np.nan_to_num(k, nan=0.0, posinf=0.0, neginf=0.0)
    k /= k.sum()
    return k

for band in BANDS:
    in_path = os.path.join(PRISTINE_DIR, f"{band}.fits")
    out_path = os.path.join(OUT_DIR, f"{band}_psf.fits")

    with fits.open(in_path, memmap=True) as hdul:
        img = hdul[0].data.astype(np.float32)
        hdr = hdul[0].header

    # kill NaNs/Infs BEFORE convolution
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

    psf = load_psf(band)

    conv = convolve_fft(
        img, psf,
        normalize_kernel=True,
        nan_treatment="fill",
        fill_value=0.0,
        preserve_nan=False,
        boundary="fill",
        allow_huge=True,
    ).astype(np.float32)

    fits.PrimaryHDU(conv, header=hdr).writeto(out_path, overwrite=True)

    # quick sanity print
    finite_frac = np.isfinite(conv).mean()
    print(f"Wrote {out_path} | finite fraction={finite_frac:.6f} | sum={np.nansum(conv):.3e}")
