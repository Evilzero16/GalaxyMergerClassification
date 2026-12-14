from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path.cwd()

SHARED_SPLIT_DIR = ROOT / "dataset/pipeline/11-MLP-morphology/shared_splits"
DEFAULT_CATALOG = ROOT / "dataset/pipeline/10-CNN/deepmerge_catalog.csv"
DEFAULT_CNN_ROOT = ROOT / "dataset/pipeline/10-CNN"
DEFAULT_OUT = ROOT / "dataset/pipeline/12-Hybrid-MLP/cnn_embeddings"

BIN_MAP = {
    "z3p0_3p5": "z3_3p5",
    "z3p5_4p0": "z3p5_4",
    "z4p0_5p0": "z4_5",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract CNN dense embeddings for split-aligned hybrid MLP experiments."
    )
    parser.add_argument("--catalog-csv", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--cnn-root", type=Path, default=DEFAULT_CNN_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint-tag",
        default="local",
        help="Subdirectory prefix/tag under cnn-root. Use 'local' for z3_3p5/z3p5_4/z4_5.",
    )
    parser.add_argument(
        "--allow-legacy-checkpoints",
        action="store_true",
        help=(
            "Allow checkpoints trained with the old CNN split. Use only as an exploratory run; "
            "proposal-aligned point 5 should use CNN checkpoints trained on shared_splits/."
        ),
    )
    return parser.parse_args()


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2))


def load_shared_assignments(bin_name: str) -> pd.DataFrame:
    path = SHARED_SPLIT_DIR / f"{bin_name}_split_assignments.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing shared split file: {path}")
    return pd.read_csv(path)


def resolve_checkpoint_dir(cnn_root: Path, cnn_bin_name: str, checkpoint_tag: str) -> Path:
    if checkpoint_tag == "local":
        return cnn_root / cnn_bin_name
    return cnn_root / f"{checkpoint_tag}_{cnn_bin_name}"


def load_checkpoint(model, checkpoint_path: Path, device: str) -> dict[str, Any]:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    return checkpoint if isinstance(checkpoint, dict) else {}


def embedding_from_model(model, images):
    import torch

    x = model.features(images)
    x = torch.flatten(x, start_dim=1)
    if hasattr(model, "pre_dense_dropout"):
        x = model.pre_dense_dropout(x)
    classifier = model.classifier
    # Local DeepMergeModel: Linear/ReLU/Linear/ReLU/Linear, embedding is 32-d penultimate activation.
    if len(classifier) >= 4:
        x = classifier[0](x)
        x = classifier[1](x)
        x = classifier[2](x)
        x = classifier[3](x)
        return x
    # Rose-like model: keep the 32-d softmax dense activation before the final linear layer.
    if len(classifier) == 3:
        x = classifier[0](x)
        x = classifier[1](x)
        return x
    raise RuntimeError(f"Unsupported classifier layout: {classifier}")


def extract_one_bin(
    args: argparse.Namespace,
    proposal_bin_name: str,
    cnn_bin_name: str,
) -> pd.DataFrame:
    import torch
    from torch.utils.data import DataLoader

    from galaxy_merger.deepmerge.config import TrainConfig
    from galaxy_merger.deepmerge.dataset import DeepMergeDataset, create_merger_label, prepare_catalog_dataframe
    from galaxy_merger.deepmerge.model import build_model

    checkpoint_dir = resolve_checkpoint_dir(args.cnn_root, cnn_bin_name, args.checkpoint_tag)
    checkpoint_path = checkpoint_dir / "model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing CNN checkpoint: {checkpoint_path}")

    if args.checkpoint_tag == "local" and not args.allow_legacy_checkpoints:
        raise RuntimeError(
            "The existing local CNN checkpoints were trained before the shared subhalo splits. "
            "For proposal-aligned point 5, train shared-split CNN checkpoints first, or rerun "
            "with --allow-legacy-checkpoints for an explicitly exploratory extraction."
        )

    config = TrainConfig(
        catalog_csv=args.catalog_csv,
        bin_name=cnn_bin_name,
        output_dir=checkpoint_dir,
        min_signal_to_noise=0.0,
        random_seed=42,
        device=args.device,
    )
    full_df, _, _, _ = prepare_catalog_dataframe(config)
    full_df, _ = create_merger_label(full_df)
    assignments = load_shared_assignments(proposal_bin_name)
    assignments = assignments.rename(columns={"split": "shared_split"})
    full_df = full_df.drop(columns=["split"], errors="ignore")
    full_df = full_df.merge(assignments, on="subhalo", how="inner", validate="many_to_one")
    if full_df.empty:
        raise RuntimeError(f"No CNN catalog rows matched shared split assignments for {proposal_bin_name}")

    dataset = DeepMergeDataset(full_df, config=config, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = build_model(config).to(args.device)
    checkpoint = load_checkpoint(model, checkpoint_path, args.device)
    model.eval()

    embeddings: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    with torch.no_grad():
        for images, _labels in loader:
            images = images.to(args.device)
            emb = embedding_from_model(model, images)
            logit = model(images)
            embeddings.append(emb.detach().cpu().numpy())
            logits.append(logit.detach().cpu().numpy())

    embedding_array = np.concatenate(embeddings, axis=0)
    logits_array = np.concatenate(logits, axis=0)
    out = full_df[["subhalo", "snapshot", "redshift", "shared_split", "merger_label"]].copy()
    out = out.rename(columns={"shared_split": "split"})
    out["bin_name"] = proposal_bin_name
    out["cnn_logit"] = logits_array
    out["cnn_pred_prob"] = 1.0 / (1.0 + np.exp(-logits_array))
    for idx in range(embedding_array.shape[1]):
        out[f"cnn_emb_{idx:03d}"] = embedding_array[:, idx]

    metadata = {
        "proposal_bin_name": proposal_bin_name,
        "cnn_bin_name": cnn_bin_name,
        "checkpoint_path": checkpoint_path,
        "checkpoint_tag": args.checkpoint_tag,
        "allow_legacy_checkpoints": args.allow_legacy_checkpoints,
        "checkpoint_best_epoch": checkpoint.get("best_epoch"),
        "checkpoint_config": checkpoint.get("config"),
        "embedding_dim": embedding_array.shape[1],
        "rows": len(out),
        "split_counts": out["split"].value_counts().to_dict(),
        "config": asdict(config),
    }
    write_json(args.output_dir / f"{proposal_bin_name}_metadata.json", metadata)
    return out


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for proposal_bin_name, cnn_bin_name in BIN_MAP.items():
        print(f"Extracting {proposal_bin_name} from {cnn_bin_name}")
        out = extract_one_bin(args, proposal_bin_name, cnn_bin_name)
        out.to_csv(args.output_dir / f"{proposal_bin_name}_cnn_embeddings.csv", index=False)
        all_rows.append(out)
    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(args.output_dir / "cnn_embeddings.csv", index=False)
    print(f"Wrote {args.output_dir / 'cnn_embeddings.csv'}")


if __name__ == "__main__":
    main()
