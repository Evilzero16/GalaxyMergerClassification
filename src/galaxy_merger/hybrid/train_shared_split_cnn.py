from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path.cwd()

from galaxy_merger.deepmerge.config import TrainConfig
from galaxy_merger.deepmerge.dataset import DeepMergeDataset, LABEL_COLUMN, prepare_catalog_dataframe
from galaxy_merger.deepmerge.model import build_model
from galaxy_merger.deepmerge.train import compute_binary_metrics, resolve_device, run_epoch, serialize_jsonable
from galaxy_merger.deepmerge.utils import save_confusion_matrix_plot, save_roc_curve_plot


SHARED_SPLIT_DIR = ROOT / "dataset/pipeline/11-MLP-morphology/shared_splits"
DEFAULT_CATALOG = ROOT / "dataset/pipeline/10-CNN/deepmerge_catalog.csv"
DEFAULT_OUT_ROOT = ROOT / "dataset/pipeline/10-CNN"

BIN_MAP = {
    "z3p0_3p5": "z3_3p5",
    "z3p5_4p0": "z3p5_4",
    "z4p0_5p0": "z4_5",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN checkpoints on shared subhalo splits.")
    parser.add_argument("--catalog-csv", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--output-prefix", default="shared_split")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-sn-per-pixel", type=float, default=0.0)
    parser.add_argument("--architecture", choices=("local", "rose_keras_like"), default="local")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-plots", action="store_true", help="Save confusion matrix and ROC plots.")
    parser.add_argument(
        "--bins",
        nargs="+",
        choices=tuple(BIN_MAP),
        default=list(BIN_MAP),
        help="Proposal-bin names to train.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serialize_jsonable(payload), indent=2))


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_shared_split(proposal_bin_name: str) -> pd.DataFrame:
    split_csv = SHARED_SPLIT_DIR / f"{proposal_bin_name}_split_assignments.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Missing shared split file: {split_csv}")
    return pd.read_csv(split_csv).rename(columns={"split": "shared_split"})


def prepare_shared_frames(config: TrainConfig, proposal_bin_name: str) -> dict[str, pd.DataFrame]:
    df, _sn_col, _flag_col, _label_source = prepare_catalog_dataframe(config)
    df = df.drop(columns=["split"], errors="ignore")
    assignments = load_shared_split(proposal_bin_name)
    df = df.merge(assignments, on="subhalo", how="inner", validate="many_to_one")
    if df.empty:
        raise RuntimeError(f"No rows match shared split assignments for {proposal_bin_name}")

    frames = {
        split: df[df["shared_split"] == split].copy().reset_index(drop=True)
        for split in ("train", "val", "test")
    }
    missing = [split for split, frame in frames.items() if frame.empty]
    if missing:
        raise RuntimeError(f"Missing rows for split(s) {missing} in {proposal_bin_name}")
    return frames


def make_loaders(config: TrainConfig, frames: dict[str, pd.DataFrame]):
    import torch
    from torch.utils.data import DataLoader

    datasets = {
        "train": DeepMergeDataset(frames["train"], config=config, augment=True),
        "val": DeepMergeDataset(frames["val"], config=config, augment=False),
        "test": DeepMergeDataset(frames["test"], config=config, augment=False),
    }
    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }


def train_one_bin(args: argparse.Namespace, proposal_bin_name: str, cnn_bin_name: str) -> None:
    import torch
    from torch import nn

    output_dir = args.output_root / f"{args.output_prefix}_{cnn_bin_name}"
    config = TrainConfig(
        catalog_csv=args.catalog_csv,
        bin_name=cnn_bin_name,
        output_dir=output_dir,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        min_signal_to_noise=args.min_sn_per_pixel,
        random_seed=args.seed,
        num_workers=args.num_workers,
        undersample_train=False,
        device=args.device,
        architecture=args.architecture,
    )

    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = prepare_shared_frames(config, proposal_bin_name)
    for split, frame in frames.items():
        frame.assign(split=split).to_csv(output_dir / f"{split}.csv", index=False)

    loaders = make_loaders(config, frames)
    model = build_model(config).to(device)
    y_train = frames["train"][LABEL_COLUMN].astype(float).to_numpy()
    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - y_train.sum())
    pos_weight = neg_count / max(pos_count, 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: list[dict[str, Any]] = []
    best_metric = float("-inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0

    print(f"\n===== Training shared CNN {proposal_bin_name} ({cnn_bin_name}) =====")
    print(
        pd.concat([frame.assign(split=split) for split, frame in frames.items()])
        .groupby("split")[LABEL_COLUMN]
        .agg(["count", "mean"])
        .to_string()
    )

    for epoch in range(1, config.max_epochs + 1):
        train_metrics, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer=optimizer)
        val_metrics, _, _ = run_epoch(model, loaders["val"], criterion, device, optimizer=None)
        monitor_value = float(val_metrics["balanced_accuracy"])
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "monitor_metric": "balanced_accuracy",
            "monitor_value": monitor_value,
        }
        history.append(record)

        if epoch == 1 or epoch % args.log_every == 0:
            print(
                f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_bal_acc={val_metrics['balanced_accuracy']:.4f} "
                f"val_f1={val_metrics['f1']:.4f}"
            )

        if monitor_value > best_metric:
            best_metric = monitor_value
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    test_metrics, test_logits, test_labels = run_epoch(model, loaders["test"], criterion, device, optimizer=None)
    test_probabilities = 1.0 / (1.0 + np.exp(-test_logits))
    test_predictions = (test_probabilities >= 0.5).astype(np.int64)

    predictions_df = frames["test"].copy()
    predictions_df["logit"] = test_logits
    predictions_df["pred_prob"] = test_probabilities
    predictions_df["pred_label"] = test_predictions
    predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": serialize_jsonable(asdict(config)),
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "shared_split_source": str(SHARED_SPLIT_DIR),
            "proposal_bin_name": proposal_bin_name,
            "pos_weight": pos_weight,
            "note": "CNN trained on shared 70/15/15 subhalo splits for proposal-aligned point 5 embeddings.",
        },
        output_dir / "model.pt",
    )

    write_json(
        output_dir / "history.json",
        {"best_epoch": best_epoch, "best_metric": best_metric, "history": history},
    )
    write_json(output_dir / "test_metrics.json", test_metrics)
    write_json(
        output_dir / "split_summary.json",
        {
            split: {
                "rows": len(frame),
                "unique_subhalos": int(frame["subhalo"].nunique()),
                "positive_fraction": float(frame[LABEL_COLUMN].mean()),
            }
            for split, frame in frames.items()
        },
    )
    if args.save_plots:
        save_confusion_matrix_plot(
            test_labels.astype(np.int64),
            test_predictions,
            output_dir / "confusion_matrix_test.png",
        )
        save_roc_curve_plot(test_labels.astype(np.int64), test_probabilities, output_dir / "roc_curve_test.png")
    print(f"{proposal_bin_name} test metrics: {test_metrics}")


def main() -> None:
    args = parse_args()
    for proposal_bin_name, cnn_bin_name in BIN_MAP.items():
        if proposal_bin_name not in args.bins:
            continue
        train_one_bin(args, proposal_bin_name, cnn_bin_name)


if __name__ == "__main__":
    main()
