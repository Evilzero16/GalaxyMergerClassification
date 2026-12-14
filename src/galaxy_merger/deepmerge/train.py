from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from galaxy_merger.deepmerge.config import BIN_CONFIGS, TrainConfig
from galaxy_merger.deepmerge.dataset import DeepMergeDataset, LABEL_COLUMN, prepare_splits
from galaxy_merger.deepmerge.model import build_model
from galaxy_merger.deepmerge.utils import compute_roc_curve, save_confusion_matrix_plot, save_roc_curve_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Rose-style DeepMerge reproduction model.")
    parser.add_argument("--catalog_csv", required=True, help="Input catalog CSV with metadata and six image-path columns.")
    parser.add_argument("--bin_name", required=True, choices=sorted(BIN_CONFIGS), help="Redshift bin to train.")
    parser.add_argument("--output_dir", required=True, help="Directory where training outputs will be written.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--min_sn_per_pixel", type=float, default=0.0)
    parser.add_argument(
        "--architecture",
        choices=("local", "rose_keras_like"),
        default="local",
        help="Model architecture to train.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Override torch device, e.g. cpu, cuda, mps.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(explicit_device: str | None) -> torch.device:
    if explicit_device:
        return torch.device(explicit_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def serialize_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: serialize_jsonable(subvalue) for key, subvalue in value.items()}
    if isinstance(value, list):
        return [serialize_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [serialize_jsonable(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serialize_jsonable(payload), indent=2))


def build_dataloaders(config: TrainConfig) -> tuple[dict[str, DataLoader], dict[str, pd.DataFrame]]:
    splits = prepare_splits(config)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    splits.train_df.assign(split="train").to_csv(output_dir / "train.csv", index=False)
    splits.val_df.assign(split="val").to_csv(output_dir / "val.csv", index=False)
    splits.test_df.assign(split="test").to_csv(output_dir / "test.csv", index=False)

    datasets = {
        "train": DeepMergeDataset(splits.train_df, config=config, augment=True),
        "val": DeepMergeDataset(splits.val_df, config=config, augment=False),
        "test": DeepMergeDataset(splits.test_df, config=config, augment=False),
    }

    loaders = {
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
    frames = {
        "train": splits.train_df,
        "val": splits.val_df,
        "test": splits.test_df,
    }
    return loaders, frames


def compute_binary_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    loss_value: float,
) -> dict[str, float]:
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    predictions = (probabilities >= 0.5).astype(np.int64)
    y_true = y_true.astype(np.int64)

    tp = int(((predictions == 1) & (y_true == 1)).sum())
    tn = int(((predictions == 0) & (y_true == 0)).sum())
    fp = int(((predictions == 1) & (y_true == 0)).sum())
    fn = int(((predictions == 0) & (y_true == 1)).sum())

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    recall = tpr
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    balanced_accuracy = 0.5 * (tpr + tnr)
    _, _, _, roc_auc = compute_roc_curve(y_true=y_true, y_score=probabilities)

    return {
        "loss": float(loss_value),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_examples = 0
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = labels.shape[0]
        total_loss += float(loss.detach().cpu().item()) * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    logits_array = np.concatenate(all_logits, axis=0) if all_logits else np.array([], dtype=np.float32)
    labels_array = np.concatenate(all_labels, axis=0) if all_labels else np.array([], dtype=np.float32)
    average_loss = total_loss / max(total_examples, 1)
    metrics = compute_binary_metrics(y_true=labels_array, logits=logits_array, loss_value=average_loss)
    return metrics, logits_array, labels_array


def train(config: TrainConfig) -> None:
    set_seed(config.random_seed)
    device = resolve_device(config.device)
    loaders, frames = build_dataloaders(config)

    model = build_model(config).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: list[dict[str, Any]] = []
    best_metric = float("-inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    bad_metric_epochs = 0
    bad_ratio_epochs = 0
    bin_cfg = config.bin_config

    for epoch in range(1, config.max_epochs + 1):
        train_metrics, _, _ = run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_metrics, _, _ = run_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        monitor_value = float(val_metrics[bin_cfg.monitor_metric])
        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "monitor_metric": bin_cfg.monitor_metric,
            "monitor_value": monitor_value,
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f}"
        )

        if monitor_value > best_metric:
            best_metric = monitor_value
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            bad_metric_epochs = 0
        else:
            bad_metric_epochs += 1

        stop_training = False
        if bin_cfg.early_stopping_mode == "metric":
            stop_training = bad_metric_epochs >= bin_cfg.patience
        elif bin_cfg.early_stopping_mode == "ratio":
            train_accuracy = max(float(train_metrics["accuracy"]), 1e-8)
            ratio = float(val_metrics["accuracy"]) / train_accuracy
            history[-1]["accuracy_ratio"] = ratio
            if ratio < float(bin_cfg.ratio_threshold):
                bad_ratio_epochs += 1
            else:
                bad_ratio_epochs = 0
            stop_training = bad_ratio_epochs >= bin_cfg.patience
        else:
            raise ValueError(f"Unsupported early stopping mode: {bin_cfg.early_stopping_mode}")

        if stop_training:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpointable model state.")

    model.load_state_dict(best_state)

    test_metrics, test_logits, test_labels = run_epoch(
        model=model,
        loader=loaders["test"],
        criterion=criterion,
        device=device,
        optimizer=None,
    )
    test_probabilities = 1.0 / (1.0 + np.exp(-test_logits))
    test_predictions = (test_probabilities >= 0.5).astype(np.int64)

    predictions_df = frames["test"].copy()
    predictions_df["logit"] = test_logits
    predictions_df["pred_prob"] = test_probabilities
    predictions_df["pred_label"] = test_predictions

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": serialize_jsonable(asdict(config)),
            "best_epoch": best_epoch,
            "best_metric": best_metric,
        },
        config.output_dir / "model.pt",
    )

    history_payload = {
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "history": history,
    }
    write_json(config.output_dir / "history.json", history_payload)
    write_json(config.output_dir / "test_metrics.json", test_metrics)
    predictions_df.to_csv(config.output_dir / "test_predictions.csv", index=False)

    save_confusion_matrix_plot(
        y_true=test_labels.astype(np.int64),
        y_pred=test_predictions.astype(np.int64),
        output_path=config.output_dir / "confusion_matrix_test.png",
    )
    save_roc_curve_plot(
        y_true=test_labels.astype(np.int64),
        y_score=test_probabilities,
        output_path=config.output_dir / "roc_curve_test.png",
    )

    print(f"Best epoch: {best_epoch}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"Test ROC AUC: {test_metrics['roc_auc']:.4f}")


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        catalog_csv=args.catalog_csv,
        bin_name=args.bin_name,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        min_signal_to_noise=args.min_sn_per_pixel,
        architecture=args.architecture,
        random_seed=args.seed,
        device=args.device,
    )
    train(config)


if __name__ == "__main__":
    main()
