from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from galaxy_merger.deepmerge.config import TrainConfig


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.block(inputs)


class WidthBatchNorm2d(nn.Module):
    """Match Keras BatchNormalization(axis=2) for NHWC tensors using NCHW input."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(width, eps=1e-3, momentum=0.01)

    def forward(self, inputs: Tensor) -> Tensor:
        n, c, h, w = inputs.shape
        x = inputs.permute(0, 2, 1, 3).reshape(n * h * c, w)
        x = self.norm(x)
        return x.reshape(n, h, c, w).permute(0, 2, 1, 3)


class SoftmaxDense(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.softmax(self.linear(inputs), dim=1)


class RoseKerasLikeConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        input_width: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(inplace=True),
            WidthBatchNorm2d(input_width),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.block(inputs)


class RoseKerasLikeModel(nn.Module):
    def __init__(self, input_channels: int = 6, image_size: int = 75) -> None:
        super().__init__()
        self.features = nn.Sequential(
            RoseKerasLikeConvBlock(input_channels, 8, 5, input_width=image_size),
            RoseKerasLikeConvBlock(8, 16, 3, input_width=image_size // 2),
            RoseKerasLikeConvBlock(16, 32, 3, input_width=image_size // 4),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, image_size, image_size)
            flattened_features = self.features(dummy).flatten(1).shape[1]

        self.classifier = nn.Sequential(
            SoftmaxDense(flattened_features, 64),
            SoftmaxDense(64, 32),
            nn.Linear(32, 1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        x = self.features(inputs)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        return x.squeeze(-1)


@dataclass(frozen=True)
class ModelVariant:
    reduced_two_block: bool = False
    dense_dropout_only: bool = False


class DeepMergeModel(nn.Module):
    def __init__(
        self,
        input_channels: int = 6,
        image_size: int = 75,
        conv_dropout: float = 0.25,
        dense_dropout: float = 0.5,
        variant: ModelVariant | None = None,
    ) -> None:
        super().__init__()
        variant = variant or ModelVariant()

        block_dropout = 0.0 if variant.dense_dropout_only else conv_dropout
        channels = [8, 16, 32]
        kernels = [5, 3, 3]

        blocks = [
            ConvBlock(input_channels, channels[0], kernels[0], block_dropout),
            ConvBlock(channels[0], channels[1], kernels[1], block_dropout),
        ]
        if not variant.reduced_two_block:
            blocks.append(ConvBlock(channels[1], channels[2], kernels[2], block_dropout))
        self.features = nn.Sequential(*blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, image_size, image_size)
            flattened_features = self.features(dummy).flatten(1).shape[1]

        self.pre_dense_dropout = nn.Dropout(dense_dropout) if dense_dropout > 0.0 else nn.Identity()
        self.classifier = nn.Sequential(
            nn.Linear(flattened_features, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )
        self.variant = variant

    def forward(self, inputs: Tensor) -> Tensor:
        x = self.features(inputs)
        x = torch.flatten(x, start_dim=1)
        x = self.pre_dense_dropout(x)
        x = self.classifier(x)
        return x.squeeze(-1)


def build_model(config: TrainConfig) -> nn.Module:
    if config.architecture == "rose_keras_like":
        return RoseKerasLikeModel(
            input_channels=len(config.filters),
            image_size=config.image_size,
        )

    variant = ModelVariant(
        reduced_two_block=config.bin_config.reduced_two_block,
        dense_dropout_only=config.bin_config.dense_dropout_only,
    )
    return DeepMergeModel(
        input_channels=len(config.filters),
        image_size=config.image_size,
        conv_dropout=config.conv_dropout,
        dense_dropout=config.dense_dropout,
        variant=variant,
    )
