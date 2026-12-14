import os
import numpy as np
from astropy.io import fits
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import detect_threshold, detect_sources


BANDS = ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]

IN_DIR = "dataset/pipeline/2-Point_Spread_Function/psf_filtered"
OUT_DIR = "dataset/pipeline/3-noise_and_bkg_sub/noise_bkgsub"
OUT_SUBDIR = "ceers_like"

# Noise model (arbitrary units; tune later)
GAIN_E_PER_UNIT = 1000.0
# SIGMA_BKG = {b: 0.01 for b in BANDS}
SIGMA_BKG = 0.05
# Background model settings (aim: smooth, not checkerboard)
BOX_SIZE = 256
FILTER_SIZE = 3
EXCLUDE_PERCENTILE = 30

# Source mask via segmentation
MASK_NSIGMA = 3.0      # detection threshold in sigma
MASK_NPIXELS = 30      # min connected pixels
MASK_DILATE = 5        # dilation iterations (integer, >=0)



def make_neighbor_kernel(kind="3x3"):
    if kind == "3x3":
        k = np.ones((3, 3), dtype=np.float32)
    elif kind == "5x5":
        k = np.ones((5, 5), dtype=np.float32)
    else:
        raise ValueError("kind must be '3x3' or '5x5'")
    k /= k.sum()
    return k

def convolve_small_same(image, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(image, dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            out += kernel[dy, dx] * padded[dy:dy + image.shape[0], dx:dx + image.shape[1]]
    return out

def add_poisson_galaxy_noise_pontoppidan(image, gain_e_per_unit, rng, kernel):
    img = np.clip(image, 0.0, None).astype(np.float32, copy=False)
    img_sum = convolve_small_same(img, kernel)

    lam_e = img_sum * float(gain_e_per_unit)
    noisy_e = rng.poisson(lam_e).astype(np.float32)
    noisy = noisy_e / float(gain_e_per_unit)

    eps = 1e-12
    noisy_scaled = noisy * (img / (img_sum + eps))
    return noisy_scaled.astype(np.float32)

def add_background_noise(image, sigma, rng):
    return image + rng.normal(0.0, float(sigma), size=image.shape).astype(np.float32)



def dilate_mask(mask, iterations=1):
    """
    Simple binary dilation without scipy:
    expand mask by 8-neighborhood for 'iterations' steps.
    """
    if iterations <= 0:
        return mask
    m = mask.astype(bool)
    for _ in range(iterations):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        # 3x3 neighborhood OR
        m = (
            p[0:-2, 0:-2] | p[0:-2, 1:-1] | p[0:-2, 2:] |
            p[1:-1, 0:-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
            p[2:  , 0:-2] | p[2:  , 1:-1] | p[2:  , 2:]
        )
    return m.astype(np.uint8)

def make_source_mask_segmentation(image):
    """
    Build a source mask using photutils segmentation:
    - estimate threshold (nsigma above background)
    - detect sources
    - dilate mask
    """
    img = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    # detect_threshold returns an array threshold; use it directly
    threshold = detect_threshold(img, nsigma=MASK_NSIGMA)
    segm = detect_sources(img, threshold, npixels=MASK_NPIXELS)

    if segm is None:
        mask = np.zeros(img.shape, dtype=np.uint8)
    else:
        mask = (segm.data > 0).astype(np.uint8)

    mask = dilate_mask(mask, iterations=MASK_DILATE)
    return mask



def subtract_background(image):
    img = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    src_mask = make_source_mask_segmentation(img)

    bkg_estimator = MedianBackground()
    bkg = Background2D(
        img,
        box_size=(BOX_SIZE, BOX_SIZE),
        filter_size=(FILTER_SIZE, FILTER_SIZE),
        bkg_estimator=bkg_estimator,
        exclude_percentile=EXCLUDE_PERCENTILE,
        mask=src_mask.astype(bool),
    )

    bkg_model = bkg.background.astype(np.float32)
    img_sub = (img - bkg_model).astype(np.float32)
    return img_sub, bkg_model, src_mask



def main():
    rng = np.random.default_rng(0)
    out_ceers = os.path.join(OUT_DIR, OUT_SUBDIR)
    os.makedirs(out_ceers, exist_ok=True)

    neigh_kernel = make_neighbor_kernel("3x3")

    for band in BANDS:
        in_path = os.path.join(IN_DIR, f"{band}_psf.fits")
        if not os.path.exists(in_path):
            raise FileNotFoundError(f"Missing input: {in_path}")

        with fits.open(in_path, memmap=True) as hdul:
            img = hdul[0].data.astype(np.float32, copy=False)
            hdr = hdul[0].header

        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

        # (1) shot noise proxy
        img_shot = add_poisson_galaxy_noise_pontoppidan(img, GAIN_E_PER_UNIT, rng, neigh_kernel)

        # (2) background noise
        # img_bkg = add_background_noise(img_shot, SIGMA_BKG[band], rng)
        img_bkg = add_background_noise(img_shot, SIGMA_BKG, rng)

        # (3) background subtraction with segmentation mask
        img_final, bkg_model, src_mask = subtract_background(img_bkg)

        out_img = os.path.join(out_ceers, f"{band}_ceerslike.fits")
        out_bkg = os.path.join(out_ceers, f"{band}_bkgmodel.fits")
        out_msk = os.path.join(out_ceers, f"{band}_srcmask.fits")

        fits.PrimaryHDU(img_final, header=hdr).writeto(out_img, overwrite=True)
        fits.PrimaryHDU(bkg_model, header=hdr).writeto(out_bkg, overwrite=True)
        fits.PrimaryHDU(src_mask.astype(np.uint8), header=hdr).writeto(out_msk, overwrite=True)

        print(f"Done {band} -> {out_img}")

if __name__ == "__main__":
    main()