from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

FILTERS: tuple[str, ...] = (
    "F115W",
    "F150W",
    "F200W",
    "F277W",
    "F356W",
    "F444W",
)


@dataclass(frozen=True)
class BinConfig:
    name: str
    z_min: float
    z_max: float
    reference_filter: str
    reduced_two_block: bool = False
    dense_dropout_only: bool = False
    early_stopping_mode: Literal["metric", "ratio"] = "metric"
    patience: int = 50
    ratio_threshold: float | None = None
    monitor_metric: str = "balanced_accuracy"


BIN_CONFIGS: dict[str, BinConfig] = {
    "z3_3p5": BinConfig(
        name="z3_3p5",
        z_min=3.0,
        z_max=3.5,
        reference_filter="F277W",
        dense_dropout_only=True,
        early_stopping_mode="metric",
        patience=50,
    ),
    "z3p5_4": BinConfig(
        name="z3p5_4",
        z_min=3.5,
        z_max=4.0,
        reference_filter="F277W",
        reduced_two_block=True,
        early_stopping_mode="ratio",
        patience=5,
        ratio_threshold=0.8,
    ),
    "z4_5": BinConfig(
        name="z4_5",
        z_min=4.0,
        z_max=5.0,
        reference_filter="F356W",
        early_stopping_mode="metric",
        patience=50,
    ),
}


@dataclass
class TrainConfig:
    catalog_csv: str | Path
    bin_name: str
    output_dir: str | Path
    image_size: int = 75
    batch_size: int = 32
    max_epochs: int = 300
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    conv_dropout: float = 0.25
    dense_dropout: float = 0.5
    min_signal_to_noise: float = 0.0
    train_test_split: float = 0.33
    val_fraction_of_trainval: float = 0.2
    random_seed: int = 42
    num_workers: int = 0
    undersample_train: bool = True
    positive_label: int = 1
    device: str | None = None
    architecture: Literal["local", "rose_keras_like"] = "local"
    valid_flag_values: tuple[float, ...] = (0.0, 2.0)
    filters: tuple[str, ...] = field(default_factory=lambda: FILTERS)

    def __post_init__(self) -> None:
        if self.bin_name not in BIN_CONFIGS:
            valid = ", ".join(sorted(BIN_CONFIGS))
            raise ValueError(f"Unknown bin_name={self.bin_name!r}. Expected one of: {valid}")
        self.catalog_csv = Path(self.catalog_csv)
        self.output_dir = Path(self.output_dir)
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.architecture not in {"local", "rose_keras_like"}:
            raise ValueError("architecture must be either 'local' or 'rose_keras_like'")
        if not 0.0 < self.train_test_split < 1.0:
            raise ValueError("train_test_split must be between 0 and 1")
        if not 0.0 < self.val_fraction_of_trainval < 1.0:
            raise ValueError("val_fraction_of_trainval must be between 0 and 1")

    @property
    def bin_config(self) -> BinConfig:
        return BIN_CONFIGS[self.bin_name]

    @property
    def reference_filter(self) -> str:
        return self.bin_config.reference_filter
