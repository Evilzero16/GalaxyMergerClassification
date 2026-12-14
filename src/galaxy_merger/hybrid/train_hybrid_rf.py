from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler

from galaxy_merger.hybrid import morphology as morph


ROOT = Path.cwd()
DEFAULT_EMBEDDINGS = ROOT / "dataset/pipeline/12-Hybrid-MLP/cnn_embeddings_shared_split/cnn_embeddings.csv"
DEFAULT_OUT = ROOT / "dataset/pipeline/13-Hybrid-RF"

MORPH_FEATURE_SETS = (
    "proposal_5",
    "extended_12",
    "all_rose",
    "proposal_5_six_band",
    "extended_12_six_band",
    "all_rose_six_band",
)

PARAM_DIST = {
    "max_samples": [round(x, 2) for x in np.arange(0.50, 1.00, 0.10)],
    "max_features": [2, 3, 4, 6, 8, 12, "sqrt"],
    "max_leaf_nodes": [10, 20, 40, 60, 80, 120, None],
    "max_depth": [None, 4, 6, 8, 10, 14, 20],
    "min_samples_split": [2, 4, 8, 16],
    "min_samples_leaf": [1, 2, 4, 8],
    "criterion": ["gini", "entropy"],
    "n_estimators": [300, 500, 800, 1200],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train point-6 Balanced RF on concatenated normalized morphology + CNN embeddings."
    )
    parser.add_argument(
        "--morph-feature-set",
        choices=(*MORPH_FEATURE_SETS, "all"),
        default="all",
    )
    parser.add_argument("--band", default="F277W")
    parser.add_argument("--embeddings-csv", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--selection-objective", choices=("f1", "pr_auc"), default="f1")
    parser.add_argument("--preprocessing", choices=("zscore", "pca_whiten", "zca_whiten"), default="zscore")
    parser.add_argument("--pca-variance", type=float, default=0.95)
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--whiten-eps", type=float, default=1e-5)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-num", type=int, default=181)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--precision-floor", type=float, default=0.50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--include-redshift",
        action="store_true",
        help="Append continuous redshift as an input feature.",
    )
    parser.add_argument("--dry-run", action="store_true")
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


def build_frame(args: argparse.Namespace, morph, feature_set: str) -> tuple[pd.DataFrame, list[str], str]:
    if not args.embeddings_csv.exists():
        raise FileNotFoundError(f"Missing CNN embeddings: {args.embeddings_csv}")
    morph_df, morph_cols, morph_run_name = morph.load_feature_table(feature_set, args.band)
    morph_df = morph.make_rose_label(morph_df)
    embeddings = pd.read_csv(args.embeddings_csv)
    embedding_cols = [c for c in embeddings.columns if c.startswith("cnn_emb_")]
    keep_cols = ["subhalo", "snapshot", "bin_name", "split", "cnn_logit", "cnn_pred_prob", *embedding_cols]
    frame = morph_df.merge(
        embeddings[keep_cols],
        on=["subhalo", "snapshot"],
        how="inner",
        validate="one_to_one",
    )
    if frame.empty:
        raise RuntimeError(f"No rows matched for {feature_set}")
    feature_cols = [*morph_cols, *embedding_cols]
    run_name = f"{morph_run_name}_cnn_embeddings_rf"
    if args.include_redshift:
        if "redshift" not in frame.columns:
            raise KeyError("Cannot include redshift: hybrid frame is missing redshift")
        feature_cols = [*feature_cols, "redshift"]
        run_name = f"{run_name}_with_redshift"
    if args.preprocessing != "zscore":
        run_name = f"{run_name}_{args.preprocessing}"
    return frame, feature_cols, run_name


def confusion_counts(y_true: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float, beta: float) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, pred)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f_beta": float(fbeta_score(y_true, pred, beta=beta, zero_division=0)),
        "accuracy": float((tp + tn) / max(len(y_true), 1)),
        "balanced_accuracy": float(
            0.5 * ((tp / max(tp + fn, 1)) + (tn / max(tn + fp, 1)))
        ),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fnr": float(fn / max(fn + tp, 1)),
        "fpr": float(fp / max(fp + tn, 1)),
        "fp_fn_balance_gap": float(abs(fp - fn) / max(fp + fn, 1)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def threshold_sweep(
    y_true: np.ndarray,
    prob: np.ndarray,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = [
        compute_metrics(y_true, prob, float(threshold), beta=args.beta)
        for threshold in np.linspace(args.threshold_min, args.threshold_max, args.threshold_num)
    ]
    sweep = pd.DataFrame(rows)
    best_f1 = sweep.sort_values(["f1", "balanced_accuracy"], ascending=False).iloc[0].to_dict()
    best_fbeta = sweep.sort_values(["f_beta", "balanced_accuracy"], ascending=False).iloc[0].to_dict()
    constrained = sweep[sweep["precision"] >= args.precision_floor]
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
    best_constrained["precision_floor"] = args.precision_floor
    return sweep, {
        "best_f1": best_f1,
        "best_fbeta": best_fbeta,
        "best_fbeta_constrained": best_constrained,
    }


def build_model(params: dict[str, Any], args: argparse.Namespace) -> BalancedRandomForestClassifier:
    return BalancedRandomForestClassifier(
        random_state=args.random_state,
        replacement=True,
        bootstrap=True,
        sampling_strategy="auto",
        n_jobs=args.n_jobs,
        **params,
    )


def train_one_bin(
    frame: pd.DataFrame,
    feature_cols: list[str],
    run_dir: Path,
    bin_name: str,
    args: argparse.Namespace,
    morph,
) -> None:
    bin_dir = run_dir / bin_name
    bin_dir.mkdir(parents=True, exist_ok=True)
    train_df = frame[frame["split"] == "train"].copy().reset_index(drop=True)
    val_df = frame[frame["split"] == "val"].copy().reset_index(drop=True)
    test_df = frame[frame["split"] == "test"].copy().reset_index(drop=True)
    for split, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        split_df.to_csv(bin_dir / f"{split}.csv", index=False)

    preprocessor = morph.fit_preprocessor(
        train_df,
        feature_cols,
        preprocessing=args.preprocessing,
        pca_variance=args.pca_variance,
        pca_components=args.pca_components,
        whiten_eps=args.whiten_eps,
    )
    np.savez(bin_dir / "preprocessor.npz", feature_cols=np.array(feature_cols, dtype=object), **preprocessor)
    x_train = morph.transform_features(train_df, feature_cols, preprocessor)
    y_train = train_df["rose_merger_label"].astype(int).to_numpy()
    x_val = morph.transform_features(val_df, feature_cols, preprocessor)
    y_val = val_df["rose_merger_label"].astype(int).to_numpy()
    x_test = morph.transform_features(test_df, feature_cols, preprocessor)
    y_test = test_df["rose_merger_label"].astype(int).to_numpy()

    sampled_params = list(ParameterSampler(PARAM_DIST, n_iter=args.n_trials, random_state=args.random_state))
    trial_rows = []
    best_params = None
    best_model = None
    best_score = -np.inf

    for trial, params in enumerate(sampled_params, start=1):
        model = build_model(params, args)
        model.fit(x_train, y_train)
        val_prob = model.predict_proba(x_val)[:, 1]
        sweep, best = threshold_sweep(y_val, val_prob, args)
        default = compute_metrics(y_val, val_prob, threshold=0.5, beta=args.beta)
        selection_score = (
            best["best_f1"]["f1"] if args.selection_objective == "f1" else default["pr_auc"]
        )
        row = {
            "trial": trial,
            **params,
            "selection_score": selection_score,
            "cv_default_f1": default["f1"],
            "cv_default_pr_auc": default["pr_auc"],
            "cv_default_roc_auc": default["roc_auc"],
            "cv_best_f1": best["best_f1"]["f1"],
            "cv_best_f1_threshold": best["best_f1"]["threshold"],
            "cv_best_fbeta_constrained": best["best_fbeta_constrained"]["f_beta"],
            "cv_best_fbeta_constrained_threshold": best["best_fbeta_constrained"]["threshold"],
        }
        trial_rows.append(row)
        if selection_score > best_score:
            best_score = selection_score
            best_params = params
            best_model = model

    if best_params is None or best_model is None:
        raise RuntimeError(f"No RF model selected for {bin_name}")
    pd.DataFrame(trial_rows).sort_values("selection_score", ascending=False).to_csv(
        bin_dir / "model_search.csv",
        index=False,
    )

    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    x_trainval = morph.transform_features(trainval_df, feature_cols, preprocessor)
    y_trainval = trainval_df["rose_merger_label"].astype(int).to_numpy()
    final_model = build_model(best_params, args)
    final_model.fit(x_trainval, y_trainval)
    joblib.dump(final_model, bin_dir / "rf_model.joblib")

    val_prob = best_model.predict_proba(x_val)[:, 1]
    test_prob = final_model.predict_proba(x_test)[:, 1]
    val_sweep, val_best = threshold_sweep(y_val, val_prob, args)
    val_sweep.to_csv(bin_dir / "threshold_sweep_val.csv", index=False)
    thresholds = {
        "default_0p5": 0.5,
        "f1_opt_from_val": float(val_best["best_f1"]["threshold"]),
        "f_beta_constrained_from_val": float(val_best["best_fbeta_constrained"]["threshold"]),
        "f_beta_constraint_met_on_val": bool(val_best["best_fbeta_constrained"]["constraint_met"]),
    }
    threshold_map = {
        "default_0p5": thresholds["default_0p5"],
        "f1_opt": thresholds["f1_opt_from_val"],
        "f_beta_constrained": thresholds["f_beta_constrained_from_val"],
    }
    val_metrics = {
        name: compute_metrics(y_val, val_prob, threshold, beta=args.beta)
        for name, threshold in threshold_map.items()
    }
    test_metrics = {
        name: compute_metrics(y_test, test_prob, threshold, beta=args.beta)
        for name, threshold in threshold_map.items()
    }

    importances = pd.DataFrame(
        {
            "feature": [f"transformed_feature_{idx:03d}" for idx in range(final_model.feature_importances_.shape[0])],
            "importance": final_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importances.to_csv(bin_dir / "feature_importance.csv", index=False)

    for split_name, split_df, probs in (("val", val_df, val_prob), ("test", test_df, test_prob)):
        pred_df = split_df.copy()
        pred_df["pred_prob"] = probs
        pred_df["pred_label_default_0p5"] = (probs >= thresholds["default_0p5"]).astype(int)
        pred_df["pred_label_f1_opt"] = (probs >= thresholds["f1_opt_from_val"]).astype(int)
        pred_df["pred_label_f_beta_constrained"] = (
            probs >= thresholds["f_beta_constrained_from_val"]
        ).astype(int)
        pred_df.to_csv(bin_dir / f"{split_name}_predictions.csv", index=False)

    write_json(
        bin_dir / "metrics.json",
        {
            "feature_cols": feature_cols,
            "transformed_feature_count": int(x_train.shape[1]),
            "preprocessing": args.preprocessing,
            "selection_objective": args.selection_objective,
            "best_params": best_params,
            "best_score": best_score,
            "thresholds": thresholds,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "config": vars(args),
        },
    )


def main() -> None:
    args = parse_args()
    feature_sets = MORPH_FEATURE_SETS if args.morph_feature_set == "all" else (args.morph_feature_set,)
    for feature_set in feature_sets:
        frame, feature_cols, run_name = build_frame(args, morph, feature_set)
        run_dir = args.output_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            run_dir / "run_config.json",
            {
                "morph_feature_set": feature_set,
                "band": args.band,
                "embeddings_csv": args.embeddings_csv,
                "feature_count": len(feature_cols),
                "morph_feature_count": len([c for c in feature_cols if not c.startswith("cnn_emb_")]),
                "cnn_embedding_count": len([c for c in feature_cols if c.startswith("cnn_emb_")]),
                "include_redshift": args.include_redshift,
                "feature_cols": feature_cols,
                "preprocessing": args.preprocessing,
                "note": "Point 6: Balanced RF on concatenated train-normalized morphology features and CNN embeddings.",
            },
        )
        if args.dry_run:
            print(f"Dry run complete: {run_dir}")
            print(frame.groupby(["bin_name", "split"])["rose_merger_label"].agg(["count", "mean"]).to_string())
            continue
        for bin_name, _, _ in morph.REDSHIFT_BINS:
            bin_frame = frame[frame["bin_name"] == bin_name].copy().reset_index(drop=True)
            print(f"\n===== Training {run_name} {bin_name} =====")
            print(bin_frame.groupby("split")["rose_merger_label"].agg(["count", "mean"]).to_string())
            train_one_bin(bin_frame, feature_cols, run_dir, bin_name, args, morph)


if __name__ == "__main__":
    main()
