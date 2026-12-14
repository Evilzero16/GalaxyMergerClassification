from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from astropy.io import fits
from torch import Tensor
from torch.utils.data import Dataset

from galaxy_merger.deepmerge.config import FILTERS, TrainConfig

LABEL_COLUMN = "merger_label"
PATH_COLUMNS = tuple(f"path_{band}" for band in FILTERS)
TRAIN_AUGMENTATIONS: tuple[str, ...] = (
    "identity",
    "flip_ud",
    "flip_lr",
    "flip_both",
    "rotate_45",
    "rotate_90",
    "rotate_135",
    "rotate_180",
    "rotate_225",
    "rotate_270",
    "zoom_in_1p5",
    "zoom_out_0p75",
)


@dataclass(frozen=True)
class PreparedSplits:
    full_df: pd.DataFrame
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    sn_column: str
    flag_column: str
    label_source: str


def in_merger_window(value: float | int | None, half_window_gyr: float = 0.25) -> bool:
    if value is None or pd.isna(value):
        return False
    value = float(value)
    return value >= 0.0 and value <= half_window_gyr


def _resolve_first_existing(df: pd.DataFrame, candidates: Iterable[str], description: str) -> str:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    joined = ", ".join(candidates)
    raise KeyError(f"Could not find a column for {description}. Tried: {joined}")


def create_merger_label(df: pd.DataFrame, output_col: str = LABEL_COLUMN) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    if output_col in out.columns:
        out[output_col] = out[output_col].astype(int)
        return out, output_col

    direct_candidates = (
        "rose_merger_label",
        "is_merger_250Myr",
        "is_merger_250Myr_majorminor",
        "is_merger_250Myr_major",
        "major_merger_label",
        "label_merger",
    )
    for candidate in direct_candidates:
        if candidate in out.columns:
            out[output_col] = out[candidate].astype(int)
            return out, candidate

    if {"timesincelast_all", "timeuntilnext_all"}.issubset(out.columns):
        out[output_col] = (
            out["timesincelast_all"].map(in_merger_window)
            | out["timeuntilnext_all"].map(in_merger_window)
        ).astype(int)
        return out, "timesincelast_all/timeuntilnext_all"

    if {
        "timesincelast_major",
        "timeuntilnext_major",
        "timesincelast_minor",
        "timeuntilnext_minor",
    }.issubset(out.columns):
        major = out["timesincelast_major"].map(in_merger_window) | out["timeuntilnext_major"].map(in_merger_window)
        minor = out["timesincelast_minor"].map(in_merger_window) | out["timeuntilnext_minor"].map(in_merger_window)
        out[output_col] = (major | minor).astype(int)
        return out, "major+minor +/-0.25 Gyr"

    raise KeyError(
        "Could not construct merger labels. Expected an existing label column or merger timing columns."
    )


def _path_exists(value: object) -> bool:
    if value is None or pd.isna(value):
        return False
    return Path(str(value)).expanduser().exists()


def prepare_catalog_dataframe(config: TrainConfig) -> tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(config.catalog_csv)
    df, label_source = create_merger_label(df)

    if "redshift" not in df.columns:
        raise KeyError("Catalog must contain a redshift column.")

    sn_col = _resolve_first_existing(
        df,
        ("S/N_F115W", "snpp_f115w_proxy", "sn_per_pixel"),
        "the F115W signal-to-noise filter",
    )
    flag_col = _resolve_first_existing(
        df,
        ("FlagGalfit", "flag", "flag_sersic"),
        "the Galfit flag filter",
    )

    bin_cfg = config.bin_config
    df = df.loc[(df["redshift"] >= bin_cfg.z_min) & (df["redshift"] < bin_cfg.z_max)].copy()
    flag_values = tuple(float(value) for value in config.valid_flag_values)
    df = df.loc[
        (df[sn_col].astype(float) > float(config.min_signal_to_noise))
        & (df[flag_col].astype(float).isin(flag_values))
    ].copy()

    missing = [column for column in PATH_COLUMNS if column not in df.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise KeyError(f"Catalog is missing required image path columns: {missing_text}")

    df = df.dropna(subset=list(PATH_COLUMNS)).copy()
    path_mask = pd.Series(True, index=df.index)
    for column in PATH_COLUMNS:
        path_mask &= df[column].map(_path_exists)
    df = df.loc[path_mask].copy()

    if df.empty:
        raise ValueError("No samples remain after redshift, quality, and path filtering.")

    df["bin_name"] = config.bin_name
    df = df.reset_index(drop=True)
    return df, sn_col, flag_col, label_source


def _stratified_split_class(
    indices: np.ndarray,
    test_fraction: float,
    val_fraction_of_trainval: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shuffled = indices.copy()
    rng.shuffle(shuffled)
    total = len(shuffled)

    n_test = int(round(total * test_fraction))
    if total >= 3:
        n_test = max(1, min(n_test, total - 2))
    else:
        n_test = min(n_test, max(total - 1, 0))

    test_idx = shuffled[:n_test]
    remaining = shuffled[n_test:]

    n_remaining = len(remaining)
    n_val = int(round(n_remaining * val_fraction_of_trainval))
    if n_remaining >= 2:
        n_val = max(1, min(n_val, n_remaining - 1))
    else:
        n_val = 0

    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]
    return train_idx, val_idx, test_idx


def stratified_train_val_test_split(
    df: pd.DataFrame,
    label_col: str,
    test_fraction: float,
    val_fraction_of_trainval: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for label_value in sorted(df[label_col].astype(int).unique()):
        class_indices = df.index[df[label_col].astype(int) == label_value].to_numpy()
        class_train, class_val, class_test = _stratified_split_class(
            indices=class_indices,
            test_fraction=test_fraction,
            val_fraction_of_trainval=val_fraction_of_trainval,
            rng=rng,
        )
        train_parts.append(class_train)
        val_parts.append(class_val)
        test_parts.append(class_test)

    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=int)
    val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=int)
    test_idx = np.concatenate(test_parts) if test_parts else np.array([], dtype=int)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    train_df = df.loc[train_idx].reset_index(drop=True)
    val_df = df.loc[val_idx].reset_index(drop=True)
    test_df = df.loc[test_idx].reset_index(drop=True)
    return train_df, val_df, test_df


def undersample_majority_class(df: pd.DataFrame, label_col: str, seed: int) -> pd.DataFrame:
    counts = df[label_col].value_counts()
    if counts.empty or counts.nunique() <= 1:
        return df.reset_index(drop=True)

    minority_count = int(counts.min())
    balanced_parts = []
    for label_value, group in df.groupby(label_col, sort=True):
        sample = group.sample(n=minority_count, replace=False, random_state=seed + int(label_value))
        balanced_parts.append(sample)
    balanced = pd.concat(balanced_parts, axis=0)
    balanced = balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return balanced


def prepare_splits(config: TrainConfig) -> PreparedSplits:
    df, sn_col, flag_col, label_source = prepare_catalog_dataframe(config)
    train_df, val_df, test_df = stratified_train_val_test_split(
        df=df,
        label_col=LABEL_COLUMN,
        test_fraction=config.train_test_split,
        val_fraction_of_trainval=config.val_fraction_of_trainval,
        seed=config.random_seed,
    )
    if config.undersample_train:
        train_df = undersample_majority_class(train_df, label_col=LABEL_COLUMN, seed=config.random_seed)
    return PreparedSplits(
        full_df=df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        sn_column=sn_col,
        flag_column=flag_col,
        label_source=label_source,
    )


def _load_array(path: str | Path) -> np.ndarray:
    return _load_array_cached(str(Path(path).expanduser()))


@lru_cache(maxsize=20000)
def _load_array_cached(path_string: str) -> np.ndarray:
    path = Path(path_string)
    suffix = path.suffix.lower()
    if suffix in {".fits", ".fit", ".fts", ".fz", ".gz"} or any(
        str(path).lower().endswith(ext) for ext in (".fits.gz", ".fit.gz")
    ):
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None:
                    array = np.asarray(hdu.data, dtype=np.float32)
                    break
            else:
                raise ValueError(f"No image data found in FITS file: {path}")
    elif suffix == ".npy":
        array = np.asarray(np.load(path), dtype=np.float32)
    else:
        array = np.asarray(mpimg.imread(path), dtype=np.float32)

    array = np.squeeze(array)
    if array.ndim == 3:
        array = array.mean(axis=-1)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D image at {path}, got shape {array.shape}.")
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return array


def _resize_to_image_size(array: np.ndarray, image_size: int) -> np.ndarray:
    if array.shape == (image_size, image_size):
        return array.astype(np.float32, copy=False)
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0).float()
    resized = F.interpolate(tensor, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return resized.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def normalize_stack_by_reference_filter(
    stack: np.ndarray,
    reference_filter: str,
    filters: tuple[str, ...] = FILTERS,
) -> np.ndarray:
    ref_index = filters.index(reference_filter)
    reference = stack[ref_index]
    finite_reference = np.abs(reference[np.isfinite(reference)])
    if finite_reference.size == 0:
        scale = 1.0
    else:
        scale = float(np.percentile(finite_reference, 99.0))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = float(np.max(finite_reference))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    return np.arcsinh(stack / scale).astype(np.float32)


def _affine_transform(image: Tensor, angle_degrees: float = 0.0, zoom_factor: float = 1.0) -> Tensor:
    radians = np.deg2rad(angle_degrees)
    cosine = float(np.cos(radians) / zoom_factor)
    sine = float(np.sin(radians) / zoom_factor)
    theta = torch.tensor(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0]],
        dtype=image.dtype,
        device=image.device,
    ).unsqueeze(0)
    batch = image.unsqueeze(0)
    grid = F.affine_grid(theta, batch.size(), align_corners=False)
    transformed = F.grid_sample(
        batch,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return transformed.squeeze(0)


def apply_augmentation(image: Tensor, name: str) -> Tensor:
    if name == "identity":
        return image
    if name == "flip_ud":
        return torch.flip(image, dims=(-2,))
    if name == "flip_lr":
        return torch.flip(image, dims=(-1,))
    if name == "flip_both":
        return torch.flip(image, dims=(-2, -1))
    if name == "rotate_45":
        return _affine_transform(image, angle_degrees=45.0)
    if name == "rotate_90":
        return torch.rot90(image, k=1, dims=(-2, -1))
    if name == "rotate_135":
        return _affine_transform(image, angle_degrees=135.0)
    if name == "rotate_180":
        return torch.rot90(image, k=2, dims=(-2, -1))
    if name == "rotate_225":
        return _affine_transform(image, angle_degrees=225.0)
    if name == "rotate_270":
        return torch.rot90(image, k=3, dims=(-2, -1))
    if name == "zoom_in_1p5":
        return _affine_transform(image, zoom_factor=1.5)
    if name == "zoom_out_0p75":
        return _affine_transform(image, zoom_factor=0.75)
    raise ValueError(f"Unknown augmentation {name!r}")


class DeepMergeDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        frame: pd.DataFrame,
        config: TrainConfig,
        augment: bool = False,
        augmentations: tuple[str, ...] = TRAIN_AUGMENTATIONS,
    ) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.config = config
        self.augment = augment
        self.augmentations = augmentations

    def __len__(self) -> int:
        return len(self.frame)

    def _load_stack(self, row: pd.Series) -> np.ndarray:
        channels = []
        for band in self.config.filters:
            image = _load_array(row[f"path_{band}"])
            image = _resize_to_image_size(image, self.config.image_size)
            channels.append(image)
        stack = np.stack(channels, axis=0).astype(np.float32)
        return normalize_stack_by_reference_filter(
            stack=stack,
            reference_filter=self.config.reference_filter,
            filters=self.config.filters,
        )

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        row = self.frame.iloc[index]
        image = torch.from_numpy(self._load_stack(row)).float()
        if self.augment:
            op_name = random.choice(self.augmentations)
            image = apply_augmentation(image, op_name)
        label = torch.tensor(float(row[LABEL_COLUMN]), dtype=torch.float32)
        return image, label
