from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path.cwd()
OUT_ROOT = ROOT / "dataset/pipeline/11-MLP-morphology"
BANDS = ("F115W", "F150W", "F200W", "F277W", "F356W", "F444W")
JOIN_KEYS = ("subhalo", "snapshot")
GROUP_COL = "subhalo"

REDSHIFT_BINS = (
    ("z3p0_3p5", 3.0, 3.5),
    ("z3p5_4p0", 3.5, 4.0),
    ("z4p0_5p0", 4.0, 5.0),
)

PROPOSAL_FEATURES = (
    "gini",
    "m20",
    "concentration",
    "asymmetry",
    "smoothness",
)

EXTENDED_FEATURES = (
    "gini",
    "m20",
    "concentration",
    "asymmetry",
    "smoothness",
    "gini_m20_merger",
    "multimode",
    "intensity",
    "deviation",
    "sersic_n",
    "rhalf_circ",
    "rhalf_ellip",
)

ALL_ROSE_FEATURES = (
    "gini",
    "m20",
    "concentration",
    "asymmetry",
    "smoothness",
    "gini_m20_merger",
    "gini_m20_bulge",
    "multimode",
    "intensity",
    "deviation",
    "ellipticity_asymmetry",
    "elongation_asymmetry",
    "orientation_asymmetry",
    "rpetro_circ",
    "rpetro_ellip",
    "rhalf_circ",
    "rhalf_ellip",
    "sersic_amplitude",
    "sersic_rhalf",
    "sersic_n",
    "sersic_xc",
    "sersic_yc",
    "sersic_ellip",
    "sersic_theta",
    "sn_per_pixel",
)

EXTRA_QC_COLS = (
    "multimode",
    "intensity",
    "deviation",
    "gini_m20_merger",
    "gini_m20_bulge",
    "ellipticity_asymmetry",
    "elongation_asymmetry",
    "orientation_asymmetry",
    "rpetro_circ",
    "rpetro_ellip",
    "sersic_amplitude",
    "sersic_rhalf",
    "sersic_xc",
    "sersic_yc",
    "sersic_ellip",
    "sersic_theta",
)

META_COLS = (
    "subhalo",
    "snapshot",
    "redshift",
    "mass",
    "sfr",
    "ra",
    "dec",
    "timesincelast_major",
    "timeuntilnext_major",
    "timesincelast_minor",
    "timeuntilnext_minor",
    "timesincelast_all",
    "timeuntilnext_all",
)


@dataclass(frozen=True)
class SplitFractions:
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train proposal-aligned MLP baselines on statmorph/RF morphology features."
    )
    parser.add_argument(
        "--feature-set",
        choices=(
            "proposal_5",
            "extended_12",
            "all_rose",
            "proposal_5_six_band",
            "extended_12_six_band",
            "all_rose_six_band",
        ),
        default="proposal_5",
        help="Morphology feature set to train on.",
    )
    parser.add_argument(
        "--band",
        choices=BANDS,
        default="F277W",
        help="Single-band table used for proposal_5, extended_12, or all_rose.",
    )
    parser.add_argument("--output-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[32, 16])
    parser.add_argument(
        "--preprocessing",
        choices=("zscore", "pca_whiten", "zca_whiten"),
        default="zscore",
        help="Feature preprocessing after train-median imputation and train z-scoring.",
    )
    parser.add_argument(
        "--pca-variance",
        type=float,
        default=0.95,
        help="Explained variance target for pca_whiten when --pca-components is unset.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=None,
        help="Fixed PCA component count for pca_whiten. Defaults to --pca-variance target.",
    )
    parser.add_argument("--whiten-eps", type=float, default=1e-5)
    parser.add_argument(
        "--backend",
        choices=("auto", "torch", "numpy"),
        default="auto",
        help="Training backend. auto prefers torch and falls back to a NumPy MLP.",
    )
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-num", type=int, default=181)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--precision-floor", type=float, default=0.50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", default=None, help="Torch device override, e.g. cpu, cuda, mps.")
    parser.add_argument(
        "--include-redshift",
        action="store_true",
        help="Append continuous redshift as an input feature.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build tables and shared splits but skip torch training.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2))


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


def make_rose_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    recent_major = out["timesincelast_major"].between(0, 0.25)
    upcoming_major = out["timeuntilnext_major"].between(0, 0.25)
    recent_minor = out["timesincelast_minor"].between(0, 0.25)
    upcoming_minor = out["timeuntilnext_minor"].between(0, 0.25)
    out["rose_merger_label"] = (
        recent_major | upcoming_major | recent_minor | upcoming_minor
    ).astype(int)
    return out


def load_single_band_table(band: str, feature_names: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    train_csv = ROOT / f"dataset/pipeline/7-training_tables/{band}/training_table_{band}_morph_clean_strict.csv"
    qc_csv = ROOT / f"dataset/pipeline/6-morphology_qc/{band}/statmorph_features_{band}_z3to5_clean_strict.csv"
    df = pd.read_csv(train_csv)

    if qc_csv.exists():
        qc = pd.read_csv(qc_csv)
        available_extra = [c for c in [*JOIN_KEYS, *EXTRA_QC_COLS] if c in qc.columns]
        qc_small = qc[available_extra].drop_duplicates(list(JOIN_KEYS), keep="first")
        df = df.merge(qc_small, on=list(JOIN_KEYS), how="left")

    available_features = [c for c in feature_names if c in df.columns]
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise KeyError(f"{band} table is missing required features: {missing}")

    required = [*META_COLS, *available_features]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise KeyError(f"{band} table is missing required columns: {missing_required}")

    return df[required].copy(), available_features


def load_six_band_table(feature_names: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    anchor, _ = load_single_band_table("F277W", PROPOSAL_FEATURES)
    stacked = anchor[[c for c in META_COLS if c in anchor.columns]].copy()
    feature_cols: list[str] = []

    for band in BANDS:
        band_df, band_features = load_single_band_table(band, feature_names)
        keep_cols = [*JOIN_KEYS, *band_features]
        band_df = band_df[keep_cols].copy()
        rename_map = {feature: f"{band}_{feature}" for feature in band_features}
        band_df.rename(columns=rename_map, inplace=True)
        stacked = stacked.merge(band_df, on=list(JOIN_KEYS), how="inner")
        feature_cols.extend(rename_map.values())

    stacked = stacked.drop_duplicates(list(JOIN_KEYS), keep="first").reset_index(drop=True)
    return stacked, feature_cols


def load_feature_table(feature_set: str, band: str) -> tuple[pd.DataFrame, list[str], str]:
    if feature_set == "proposal_5":
        df, feature_cols = load_single_band_table(band, PROPOSAL_FEATURES)
        return df, feature_cols, f"{feature_set}_{band}"
    if feature_set == "extended_12":
        df, feature_cols = load_single_band_table(band, EXTENDED_FEATURES)
        return df, feature_cols, f"{feature_set}_{band}"
    if feature_set == "all_rose":
        df, feature_cols = load_single_band_table(band, ALL_ROSE_FEATURES)
        return df, feature_cols, f"{feature_set}_{band}"
    if feature_set == "proposal_5_six_band":
        df, feature_cols = load_six_band_table(PROPOSAL_FEATURES)
        return df, feature_cols, feature_set
    if feature_set == "extended_12_six_band":
        df, feature_cols = load_six_band_table(EXTENDED_FEATURES)
        return df, feature_cols, feature_set
    if feature_set == "all_rose_six_band":
        df, feature_cols = load_six_band_table(ALL_ROSE_FEATURES)
        return df, feature_cols, feature_set
    raise ValueError(f"Unknown feature_set={feature_set!r}")


def stratified_group_split(
    df: pd.DataFrame,
    label_col: str,
    fractions: SplitFractions,
    random_state: int,
) -> pd.Series:
    total_fraction = fractions.train + fractions.val + fractions.test
    if not math.isclose(total_fraction, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_fraction}")

    rng = np.random.default_rng(random_state)
    group_labels = df.groupby(GROUP_COL)[label_col].max().astype(int)
    assignments: dict[Any, str] = {}

    for label_value in sorted(group_labels.unique()):
        groups = group_labels.index[group_labels == label_value].to_numpy()
        rng.shuffle(groups)
        n_groups = len(groups)
        n_train = int(round(n_groups * fractions.train))
        n_val = int(round(n_groups * fractions.val))

        if n_groups >= 3:
            n_train = max(1, min(n_train, n_groups - 2))
            n_val = max(1, min(n_val, n_groups - n_train - 1))
        elif n_groups == 2:
            n_train = 1
            n_val = 0
        elif n_groups == 1:
            n_train = 1
            n_val = 0

        train_groups = groups[:n_train]
        val_groups = groups[n_train : n_train + n_val]
        test_groups = groups[n_train + n_val :]

        assignments.update({group: "train" for group in train_groups})
        assignments.update({group: "val" for group in val_groups})
        assignments.update({group: "test" for group in test_groups})

    return df[GROUP_COL].map(assignments)


def add_or_load_shared_splits(
    df: pd.DataFrame,
    output_root: Path,
    random_state: int,
    split_dir_name: str = "shared_splits",
) -> pd.DataFrame:
    split_dir = output_root / split_dir_name
    split_dir.mkdir(parents=True, exist_ok=True)
    all_parts = []

    for bin_name, zmin, zmax in REDSHIFT_BINS:
        split_csv = split_dir / f"{bin_name}_split_assignments.csv"
        sub = df[(df["redshift"] >= zmin) & (df["redshift"] < zmax)].copy()
        if split_csv.exists():
            assignments = pd.read_csv(split_csv)
            sub = sub.merge(assignments, on=[GROUP_COL], how="left", validate="many_to_one")
            if sub["split"].isna().any():
                raise RuntimeError(f"Existing split file does not cover all {bin_name} rows: {split_csv}")
        else:
            sub["split"] = stratified_group_split(
                sub,
                label_col="rose_merger_label",
                fractions=SplitFractions(),
                random_state=random_state,
            )
            assignments = (
                sub[[GROUP_COL, "split"]]
                .drop_duplicates(GROUP_COL, keep="first")
                .sort_values(GROUP_COL)
            )
            assignments.to_csv(split_csv, index=False)

        sub["bin_name"] = bin_name
        all_parts.append(sub)

    with_splits = pd.concat(all_parts, ignore_index=True)
    summary_rows = []
    for (bin_name, split), group in with_splits.groupby(["bin_name", "split"], sort=True):
        summary_rows.append(
            {
                "bin_name": bin_name,
                "split": split,
                "rows": int(len(group)),
                "unique_subhalos": int(group[GROUP_COL].nunique()),
                "positive_fraction": float(group["rose_merger_label"].mean()),
            }
        )
    pd.DataFrame(summary_rows).to_csv(split_dir / "split_summary.csv", index=False)
    return with_splits


def split_dir_name_for_run(run_name: str) -> str:
    base_name = run_name.replace("_with_redshift", "")
    if base_name.endswith(("_pca_whiten", "_zca_whiten")):
        base_name = base_name.rsplit("_", 2)[0]
    if base_name.endswith("_F277W") or "six_band" in base_name:
        return "shared_splits"
    return f"shared_splits_{base_name}"


def fit_preprocessor(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    preprocessing: str = "zscore",
    pca_variance: float = 0.95,
    pca_components: int | None = None,
    whiten_eps: float = 1e-5,
) -> dict[str, np.ndarray]:
    x_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    medians = np.nanmedian(x_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
    imputed = np.where(np.isnan(x_train), medians, x_train)
    means = imputed.mean(axis=0).astype(np.float32)
    stds = imputed.std(axis=0).astype(np.float32)
    stds = np.where(stds > 0, stds, 1.0).astype(np.float32)
    preprocessor: dict[str, np.ndarray | str | float | int] = {
        "medians": medians,
        "means": means,
        "stds": stds,
        "preprocessing": preprocessing,
        "whiten_eps": float(whiten_eps),
    }

    z_train = ((imputed - means) / stds).astype(np.float32)
    if preprocessing in {"pca_whiten", "zca_whiten"}:
        _u, singular_values, vt = np.linalg.svd(z_train, full_matrices=False)
        eigenvalues = (singular_values**2 / max(len(z_train) - 1, 1)).astype(np.float32)
        explained = eigenvalues / max(float(eigenvalues.sum()), 1e-12)
        cumulative = np.cumsum(explained)
        if pca_components is None:
            n_components = int(np.searchsorted(cumulative, pca_variance, side="left") + 1)
        else:
            n_components = int(pca_components)
        n_components = max(1, min(n_components, vt.shape[0]))
        preprocessor.update(
            {
                "components": vt[:n_components].astype(np.float32),
                "eigenvalues": eigenvalues[:n_components].astype(np.float32),
                "n_components": int(n_components),
                "explained_variance": explained[:n_components].astype(np.float32),
                "explained_variance_sum": float(explained[:n_components].sum()),
            }
        )
    elif preprocessing != "zscore":
        raise ValueError(f"Unsupported preprocessing={preprocessing!r}")
    return preprocessor


def transform_features(
    frame: pd.DataFrame,
    feature_cols: list[str],
    preprocessor: dict[str, np.ndarray],
) -> np.ndarray:
    x = frame[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    x = np.where(np.isnan(x), preprocessor["medians"], x)
    z = ((x - preprocessor["means"]) / preprocessor["stds"]).astype(np.float32)
    preprocessing = preprocessor.get("preprocessing", "zscore")
    if preprocessing == "zscore":
        return z
    components = preprocessor["components"]
    eigenvalues = preprocessor["eigenvalues"]
    whitened_scores = (z @ components.T) / np.sqrt(eigenvalues + float(preprocessor["whiten_eps"]))
    if preprocessing == "pca_whiten":
        return whitened_scores.astype(np.float32)
    if preprocessing == "zca_whiten":
        return (whitened_scores @ components).astype(np.float32)
    raise ValueError(f"Unsupported preprocessing={preprocessing!r}")


def binary_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float, beta: float) -> dict[str, float]:
    y_true = y_true.astype(int)
    pred = (prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    beta2 = beta * beta
    f_beta = (1 + beta2) * precision * recall / max(beta2 * precision + recall, 1e-12)
    tpr = recall
    tnr = tn / max(tn + fp, 1)
    accuracy = (tp + tn) / max(len(y_true), 1)
    balance_gap = abs(fp - fn) / max(fp + fn, 1)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f_beta": float(f_beta),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "fnr": float(fn / max(fn + tp, 1)),
        "fpr": float(fp / max(fp + tn, 1)),
        "fp_fn_balance_gap": float(balance_gap),
    }


def ranking_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    y_true = y_true.astype(int)
    order = np.argsort(prob)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(prob) + 1)
    positives = y_true == 1
    negatives = y_true == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        roc_auc = float("nan")
    else:
        rank_sum_pos = float(ranks[positives].sum())
        roc_auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    desc = np.argsort(-prob)
    y_sorted = y_true[desc]
    if n_pos == 0:
        pr_auc = float("nan")
    else:
        cum_tp = np.cumsum(y_sorted == 1)
        precision = cum_tp / np.arange(1, len(y_sorted) + 1)
        pr_auc = float(precision[y_sorted == 1].sum() / n_pos)

    return {"roc_auc": float(roc_auc), "pr_auc": float(pr_auc)}


def threshold_sweep(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold_min: float,
    threshold_max: float,
    threshold_num: int,
    beta: float,
    precision_floor: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    for threshold in np.linspace(threshold_min, threshold_max, threshold_num):
        rows.append(binary_metrics(y_true, prob, float(threshold), beta=beta))
    sweep = pd.DataFrame(rows)
    best_f1 = sweep.sort_values(["f1", "balanced_accuracy"], ascending=False).iloc[0].to_dict()
    best_fbeta = sweep.sort_values(["f_beta", "balanced_accuracy"], ascending=False).iloc[0].to_dict()
    constrained = sweep[sweep["precision"] >= precision_floor]
    if constrained.empty:
        best_constrained = dict(best_fbeta)
        best_constrained["constraint_met"] = False
    else:
        best_constrained = (
            constrained.sort_values(
                ["f_beta", "fp_fn_balance_gap", "fn", "precision"],
                ascending=[False, True, True, False],
            )
            .iloc[0]
            .to_dict()
        )
        best_constrained["constraint_met"] = True
    best_constrained["precision_floor"] = precision_floor
    return sweep, {
        "best_f1": best_f1,
        "best_fbeta": best_fbeta,
        "best_fbeta_constrained": best_constrained,
    }


def resolve_device(explicit_device: str | None):
    import torch

    if explicit_device:
        return torch.device(explicit_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(input_dim: int, hidden_sizes: list[int], dropout: float):
    import torch
    from torch import nn

    layers: list[nn.Module] = []
    prev = input_dim
    for hidden in hidden_sizes:
        layers.extend(
            [
                nn.Linear(prev, hidden),
                nn.ReLU(),
                nn.BatchNorm1d(hidden),
                nn.Dropout(dropout),
            ]
        )
        prev = hidden
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def train_one_bin(
    frame: pd.DataFrame,
    feature_cols: list[str],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = frame[frame["split"] == "train"].copy().reset_index(drop=True)
    val_df = frame[frame["split"] == "val"].copy().reset_index(drop=True)
    test_df = frame[frame["split"] == "test"].copy().reset_index(drop=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    preprocessor = fit_preprocessor(
        train_df,
        feature_cols,
        preprocessing=args.preprocessing,
        pca_variance=args.pca_variance,
        pca_components=args.pca_components,
        whiten_eps=args.whiten_eps,
    )
    np.savez(output_dir / "preprocessor.npz", feature_cols=np.array(feature_cols, dtype=object), **preprocessor)

    x_train = transform_features(train_df, feature_cols, preprocessor)
    y_train = train_df["rose_merger_label"].to_numpy(dtype=np.float32)
    x_val = transform_features(val_df, feature_cols, preprocessor)
    y_val = val_df["rose_merger_label"].to_numpy(dtype=np.float32)
    x_test = transform_features(test_df, feature_cols, preprocessor)
    y_test = test_df["rose_merger_label"].to_numpy(dtype=np.float32)

    random.seed(args.random_state)
    np.random.seed(args.random_state)
    torch.manual_seed(args.random_state)

    device = resolve_device(args.device)
    model = build_model(x_train.shape[1], args.hidden_sizes, args.dropout).to(device)
    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - y_train.sum())
    pos_weight_value = neg_count / max(pos_count, 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    train_dataset = TensorDataset(
        torch.from_numpy(x_train).float(),
        torch.from_numpy(y_train).float(),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    history = []
    best_state = None
    best_epoch = -1
    best_val_score = -np.inf
    bad_epochs = 0

    def predict_prob(x: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(x).float().to(device)).squeeze(-1)
            return torch.sigmoid(logits).detach().cpu().numpy()

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.detach().cpu().item()) * len(yb)
            seen += len(yb)

        val_prob = predict_prob(x_val)
        val_rank = ranking_metrics(y_val, val_prob)
        val_default = binary_metrics(y_val, val_prob, threshold=0.5, beta=args.beta)
        monitor_score = val_rank["pr_auc"] if np.isfinite(val_rank["pr_auc"]) else val_default["f1"]
        record = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(seen, 1),
            "val": {**val_default, **val_rank},
            "monitor_metric": "pr_auc",
            "monitor_value": monitor_score,
        }
        history.append(record)

        if monitor_score > best_val_score:
            best_val_score = monitor_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), output_dir / "model.pt")
    write_json(output_dir / "history.json", history)

    val_prob = predict_prob(x_val)
    test_prob = predict_prob(x_test)
    val_sweep, val_best = threshold_sweep(
        y_val,
        val_prob,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_num=args.threshold_num,
        beta=args.beta,
        precision_floor=args.precision_floor,
    )
    val_sweep.to_csv(output_dir / "threshold_sweep_val.csv", index=False)
    thresholds = {
        "default_0p5": 0.5,
        "f1_opt_from_val": float(val_best["best_f1"]["threshold"]),
        "f_beta_constrained_from_val": float(val_best["best_fbeta_constrained"]["threshold"]),
        "f_beta_constraint_met_on_val": bool(val_best["best_fbeta_constrained"]["constraint_met"]),
    }

    val_metrics = {
        name: {**binary_metrics(y_val, val_prob, threshold, beta=args.beta), **ranking_metrics(y_val, val_prob)}
        for name, threshold in {
            "default_0p5": thresholds["default_0p5"],
            "f1_opt": thresholds["f1_opt_from_val"],
            "f_beta_constrained": thresholds["f_beta_constrained_from_val"],
        }.items()
    }
    test_metrics = {
        name: {**binary_metrics(y_test, test_prob, threshold, beta=args.beta), **ranking_metrics(y_test, test_prob)}
        for name, threshold in {
            "default_0p5": thresholds["default_0p5"],
            "f1_opt": thresholds["f1_opt_from_val"],
            "f_beta_constrained": thresholds["f_beta_constrained_from_val"],
        }.items()
    }

    for split_name, split_df, probs in (("val", val_df, val_prob), ("test", test_df, test_prob)):
        pred_df = split_df.copy()
        pred_df["pred_prob"] = probs
        pred_df["pred_label_default_0p5"] = (probs >= thresholds["default_0p5"]).astype(int)
        pred_df["pred_label_f1_opt"] = (probs >= thresholds["f1_opt_from_val"]).astype(int)
        pred_df["pred_label_f_beta_constrained"] = (
            probs >= thresholds["f_beta_constrained_from_val"]
        ).astype(int)
        pred_df.to_csv(output_dir / f"{split_name}_predictions.csv", index=False)

    write_json(
        output_dir / "metrics.json",
        {
            "feature_cols": feature_cols,
            "best_epoch": best_epoch,
            "best_val_score": best_val_score,
            "thresholds": thresholds,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "class_balance": {
                "train_positive_fraction": float(y_train.mean()),
                "val_positive_fraction": float(y_val.mean()),
                "test_positive_fraction": float(y_test.mean()),
                "pos_weight": pos_weight_value,
            },
            "config": {
                "max_epochs": args.max_epochs,
                "patience": args.patience,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "hidden_sizes": args.hidden_sizes,
                "preprocessing": args.preprocessing,
                "pca_variance": args.pca_variance,
                "pca_components": args.pca_components,
                "whiten_eps": args.whiten_eps,
                "beta": args.beta,
                "precision_floor": args.precision_floor,
                "random_state": args.random_state,
                "device": str(device),
            },
        },
    )


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(np.float32)


def init_numpy_model(input_dim: int, hidden_sizes: list[int], rng: np.random.Generator) -> list[dict[str, np.ndarray]]:
    dims = [input_dim, *hidden_sizes, 1]
    params = []
    for in_dim, out_dim in zip(dims[:-1], dims[1:], strict=True):
        scale = np.sqrt(2.0 / max(in_dim, 1))
        params.append(
            {
                "w": rng.normal(0.0, scale, size=(in_dim, out_dim)).astype(np.float32),
                "b": np.zeros(out_dim, dtype=np.float32),
            }
        )
    return params


def numpy_forward(
    params: list[dict[str, np.ndarray]],
    x: np.ndarray,
    dropout: float,
    rng: np.random.Generator | None,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    activations = x
    cache = []
    for layer_idx, layer in enumerate(params):
        z = activations @ layer["w"] + layer["b"]
        is_last = layer_idx == len(params) - 1
        if is_last:
            cache.append({"input": activations, "z": z})
            return z.squeeze(-1), cache
        a = relu(z)
        mask = np.ones_like(a, dtype=np.float32)
        if rng is not None and dropout > 0.0:
            keep_prob = 1.0 - dropout
            mask = (rng.random(a.shape) < keep_prob).astype(np.float32) / keep_prob
            a = a * mask
        cache.append({"input": activations, "z": z, "mask": mask})
        activations = a
    raise RuntimeError("NumPy MLP has no output layer")


def numpy_predict(params: list[dict[str, np.ndarray]], x: np.ndarray) -> np.ndarray:
    logits, _ = numpy_forward(params, x, dropout=0.0, rng=None)
    return sigmoid(logits)


def numpy_train_step(
    params: list[dict[str, np.ndarray]],
    x: np.ndarray,
    y: np.ndarray,
    pos_weight: float,
    dropout: float,
    rng: np.random.Generator,
) -> tuple[float, list[dict[str, np.ndarray]]]:
    logits, cache = numpy_forward(params, x, dropout=dropout, rng=rng)
    prob = sigmoid(logits)
    weights = np.where(y == 1.0, pos_weight, 1.0).astype(np.float32)
    eps = 1e-7
    loss = -np.mean(weights * (y * np.log(prob + eps) + (1.0 - y) * np.log(1.0 - prob + eps)))
    grad = ((prob - y) * weights / max(len(y), 1)).reshape(-1, 1).astype(np.float32)

    grads: list[dict[str, np.ndarray]] = []
    for layer_idx in reversed(range(len(params))):
        layer_cache = cache[layer_idx]
        x_in = layer_cache["input"]
        grads.append(
            {
                "w": x_in.T @ grad,
                "b": grad.sum(axis=0),
            }
        )
        if layer_idx > 0:
            grad = grad @ params[layer_idx]["w"].T
            prev_cache = cache[layer_idx - 1]
            grad = grad * relu_grad(prev_cache["z"]) * prev_cache["mask"]

    grads.reverse()
    return float(loss), grads


def adamw_update(
    params: list[dict[str, np.ndarray]],
    grads: list[dict[str, np.ndarray]],
    moments: list[dict[str, np.ndarray]],
    step: int,
    learning_rate: float,
    weight_decay: float,
) -> None:
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    for layer, grad, moment in zip(params, grads, moments, strict=True):
        for key in ("w", "b"):
            moment[f"m_{key}"] = beta1 * moment[f"m_{key}"] + (1.0 - beta1) * grad[key]
            moment[f"v_{key}"] = beta2 * moment[f"v_{key}"] + (1.0 - beta2) * (grad[key] ** 2)
            m_hat = moment[f"m_{key}"] / (1.0 - beta1**step)
            v_hat = moment[f"v_{key}"] / (1.0 - beta2**step)
            if key == "w":
                layer[key] *= 1.0 - learning_rate * weight_decay
            layer[key] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)


def train_one_bin_numpy(
    frame: pd.DataFrame,
    feature_cols: list[str],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = frame[frame["split"] == "train"].copy().reset_index(drop=True)
    val_df = frame[frame["split"] == "val"].copy().reset_index(drop=True)
    test_df = frame[frame["split"] == "test"].copy().reset_index(drop=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    preprocessor = fit_preprocessor(
        train_df,
        feature_cols,
        preprocessing=args.preprocessing,
        pca_variance=args.pca_variance,
        pca_components=args.pca_components,
        whiten_eps=args.whiten_eps,
    )
    np.savez(output_dir / "preprocessor.npz", feature_cols=np.array(feature_cols, dtype=object), **preprocessor)

    x_train = transform_features(train_df, feature_cols, preprocessor)
    y_train = train_df["rose_merger_label"].to_numpy(dtype=np.float32)
    x_val = transform_features(val_df, feature_cols, preprocessor)
    y_val = val_df["rose_merger_label"].to_numpy(dtype=np.float32)
    x_test = transform_features(test_df, feature_cols, preprocessor)
    y_test = test_df["rose_merger_label"].to_numpy(dtype=np.float32)

    rng = np.random.default_rng(args.random_state)
    params = init_numpy_model(x_train.shape[1], args.hidden_sizes, rng)
    moments = [
        {
            "m_w": np.zeros_like(layer["w"]),
            "v_w": np.zeros_like(layer["w"]),
            "m_b": np.zeros_like(layer["b"]),
            "v_b": np.zeros_like(layer["b"]),
        }
        for layer in params
    ]
    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - y_train.sum())
    pos_weight_value = neg_count / max(pos_count, 1.0)

    history = []
    best_params = None
    best_epoch = -1
    best_val_score = -np.inf
    bad_epochs = 0
    step = 0

    for epoch in range(1, args.max_epochs + 1):
        order = rng.permutation(len(x_train))
        train_losses = []
        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            step += 1
            loss, grads = numpy_train_step(
                params,
                x_train[batch_idx],
                y_train[batch_idx],
                pos_weight=pos_weight_value,
                dropout=args.dropout,
                rng=rng,
            )
            adamw_update(
                params,
                grads,
                moments,
                step=step,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            train_losses.append(loss)

        val_prob = numpy_predict(params, x_val)
        val_rank = ranking_metrics(y_val, val_prob)
        val_default = binary_metrics(y_val, val_prob, threshold=0.5, beta=args.beta)
        monitor_score = val_rank["pr_auc"] if np.isfinite(val_rank["pr_auc"]) else val_default["f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
                "val": {**val_default, **val_rank},
                "monitor_metric": "pr_auc",
                "monitor_value": monitor_score,
            }
        )

        if monitor_score > best_val_score:
            best_val_score = monitor_score
            best_epoch = epoch
            best_params = [{"w": layer["w"].copy(), "b": layer["b"].copy()} for layer in params]
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            break

    if best_params is not None:
        params = best_params
    save_payload = {}
    for idx, layer in enumerate(params):
        save_payload[f"w_{idx}"] = layer["w"]
        save_payload[f"b_{idx}"] = layer["b"]
    np.savez(output_dir / "model_numpy.npz", **save_payload)
    write_json(output_dir / "history.json", history)

    val_prob = numpy_predict(params, x_val)
    test_prob = numpy_predict(params, x_test)
    val_sweep, val_best = threshold_sweep(
        y_val,
        val_prob,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_num=args.threshold_num,
        beta=args.beta,
        precision_floor=args.precision_floor,
    )
    val_sweep.to_csv(output_dir / "threshold_sweep_val.csv", index=False)
    thresholds = {
        "default_0p5": 0.5,
        "f1_opt_from_val": float(val_best["best_f1"]["threshold"]),
        "f_beta_constrained_from_val": float(val_best["best_fbeta_constrained"]["threshold"]),
        "f_beta_constraint_met_on_val": bool(val_best["best_fbeta_constrained"]["constraint_met"]),
    }

    val_metrics = {
        name: {**binary_metrics(y_val, val_prob, threshold, beta=args.beta), **ranking_metrics(y_val, val_prob)}
        for name, threshold in {
            "default_0p5": thresholds["default_0p5"],
            "f1_opt": thresholds["f1_opt_from_val"],
            "f_beta_constrained": thresholds["f_beta_constrained_from_val"],
        }.items()
    }
    test_metrics = {
        name: {**binary_metrics(y_test, test_prob, threshold, beta=args.beta), **ranking_metrics(y_test, test_prob)}
        for name, threshold in {
            "default_0p5": thresholds["default_0p5"],
            "f1_opt": thresholds["f1_opt_from_val"],
            "f_beta_constrained": thresholds["f_beta_constrained_from_val"],
        }.items()
    }

    for split_name, split_df, probs in (("val", val_df, val_prob), ("test", test_df, test_prob)):
        pred_df = split_df.copy()
        pred_df["pred_prob"] = probs
        pred_df["pred_label_default_0p5"] = (probs >= thresholds["default_0p5"]).astype(int)
        pred_df["pred_label_f1_opt"] = (probs >= thresholds["f1_opt_from_val"]).astype(int)
        pred_df["pred_label_f_beta_constrained"] = (
            probs >= thresholds["f_beta_constrained_from_val"]
        ).astype(int)
        pred_df.to_csv(output_dir / f"{split_name}_predictions.csv", index=False)

    write_json(
        output_dir / "metrics.json",
        {
            "feature_cols": feature_cols,
            "backend": "numpy",
            "best_epoch": best_epoch,
            "best_val_score": best_val_score,
            "thresholds": thresholds,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "class_balance": {
                "train_positive_fraction": float(y_train.mean()),
                "val_positive_fraction": float(y_val.mean()),
                "test_positive_fraction": float(y_test.mean()),
                "pos_weight": pos_weight_value,
            },
            "config": {
                "max_epochs": args.max_epochs,
                "patience": args.patience,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "hidden_sizes": args.hidden_sizes,
                "preprocessing": args.preprocessing,
                "pca_variance": args.pca_variance,
                "pca_components": args.pca_components,
                "whiten_eps": args.whiten_eps,
                "beta": args.beta,
                "precision_floor": args.precision_floor,
                "random_state": args.random_state,
            },
        },
    )


def choose_backend(requested: str) -> str:
    if requested == "numpy":
        return "numpy"
    if requested == "torch":
        return "torch"
    try:
        import torch  # noqa: F401
    except ImportError:
        return "numpy"
    return "torch"


def main() -> None:
    args = parse_args()
    df, feature_cols, run_name = load_feature_table(args.feature_set, args.band)
    if args.include_redshift:
        if "redshift" not in df.columns:
            raise KeyError("Cannot include redshift: feature table is missing redshift")
        feature_cols = [*feature_cols, "redshift"]
        run_name = f"{run_name}_with_redshift"
    if args.preprocessing != "zscore":
        run_name = f"{run_name}_{args.preprocessing}"
    labeled = make_rose_label(df)
    with_splits = add_or_load_shared_splits(
        labeled,
        output_root=args.output_root,
        random_state=args.random_state,
        split_dir_name=split_dir_name_for_run(run_name),
    )

    run_dir = args.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "run_config.json",
        {
            "args": vars(args),
            "feature_cols": feature_cols,
            "redshift_bins": REDSHIFT_BINS,
            "split_fractions": asdict(SplitFractions()),
            "label": "Rose-style major-or-minor merger within +/-250 Myr",
            "backend": choose_backend(args.backend),
        },
    )

    if args.dry_run:
        print(f"Dry run complete: {run_dir}")
        print(f"features={len(feature_cols)}")
        return

    for bin_name, _, _ in REDSHIFT_BINS:
        bin_frame = with_splits[with_splits["bin_name"] == bin_name].copy().reset_index(drop=True)
        print(f"\n===== Training {run_name} {bin_name} =====")
        print(
            bin_frame.groupby("split")["rose_merger_label"]
            .agg(["count", "mean"])
            .to_string()
        )
        backend = choose_backend(args.backend)
        if backend == "torch":
            train_one_bin(bin_frame, feature_cols, run_dir / bin_name, args)
        else:
            train_one_bin_numpy(bin_frame, feature_cols, run_dir / bin_name, args)


if __name__ == "__main__":
    main()
