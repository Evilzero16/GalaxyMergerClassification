import os
import json
import argparse
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from sklearn.model_selection import GroupShuffleSplit, ParameterSampler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


ROOT = Path.cwd()

FEATURE_COLS = [
    # CAS
    "concentration",
    "asymmetry",
    "smoothness",
    "gini",
    "m20",
    # Derived Gini-M20 combination (strongest individual statmorph discriminator)
    "gini_m20_merger",
    # MID statistics
    "multimode",
    "intensity",
    "deviation",
    # Structural
    "sersic_n",
    "rhalf_circ",
    "rhalf_ellip",
]

# Columns needed from the QC CSV that are not in the training table
EXTRA_QC_COLS = ["multimode", "intensity", "deviation", "gini_m20_merger", "gini_m20_bulge",
                 "ellipticity_asymmetry", "elongation_asymmetry"]

GROUP_COL = "subhalo"
TRAIN_FRAC = 0.67
CV_FRAC_OF_TRAIN = 0.20
RANDOM_STATE = 42
BANDS = ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]

REDSHIFT_BINS = [
    ("z3p0_3p5", 3.0, 3.5),
    ("z3p5_4p0", 3.5, 4.0),
    ("z4p0_5p0", 4.0, 5.0),
]

PARAM_DIST = {
    "model__max_samples": [round(x, 2) for x in np.arange(0.50, 1.00, 0.05)],
    "model__max_features": [2, 3, 4, 5, 6, 8, "sqrt"],
    "model__max_leaf_nodes": list(range(5, 121, 5)),
    "model__max_depth": [None, 4, 6, 8, 10, 14, 20, 30],
    "model__min_samples_split": [2, 4, 8, 16],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__criterion": ["gini", "entropy"],
    "model__n_estimators": list(range(400, 2201, 100)),
}

N_TRIALS = 200


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--band", required=True, type=str,
                   help="Single band (e.g., F115W) or 'all' for all supported bands.")
    p.add_argument("--n-trials", type=int, default=N_TRIALS,
                   help="Number of random hyperparameter trials per redshift bin.")
    p.add_argument("--selection-objective", type=str, default="f3", choices=["f1", "f3"],
                   help="Objective used to select best hyperparameter trial on CV.")
    p.add_argument("--beta", type=float, default=3.0,
                   help="Beta for F-beta threshold optimization.")
    p.add_argument("--precision-floor", type=float, default=0.50,
                   help="Minimum precision required for constrained threshold selection.")
    p.add_argument("--threshold-min", type=float, default=0.05,
                   help="Minimum probability threshold for sweep.")
    p.add_argument("--threshold-max", type=float, default=0.95,
                   help="Maximum probability threshold for sweep.")
    p.add_argument("--threshold-num", type=int, default=181,
                   help="Number of threshold points in sweep.")
    p.add_argument("--random-state", type=int, default=RANDOM_STATE,
                   help="Random seed for splits and parameter sampling.")
    return p.parse_args()


def make_rose_label(df):
    out = df.copy()

    recent_major = out["timesincelast_major"].notna() & (out["timesincelast_major"] <= 0.25)
    upcoming_major = out["timeuntilnext_major"].notna() & (out["timeuntilnext_major"] <= 0.25)

    recent_minor = out["timesincelast_minor"].notna() & (out["timesincelast_minor"] <= 0.25)
    upcoming_minor = out["timeuntilnext_minor"].notna() & (out["timeuntilnext_minor"] <= 0.25)

    out["rose_merger_label"] = (
        recent_major | upcoming_major | recent_minor | upcoming_minor
    ).astype(int)

    return out


def confusion_counts(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def compute_metrics(y_true, prob, threshold=0.5, beta=3.0):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, pred)
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    balance_gap = float(abs(fp - fn) / max(fp + fn, 1))
    return {
        "threshold": threshold,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f_beta": float(fbeta_score(y_true, pred, beta=beta, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fnr": fnr,
        "fpr": fpr,
        "fp_fn_balance_gap": balance_gap,
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist()
    }


def find_best_f1_threshold(y_true, prob, thresholds, beta):
    best = None
    best_score = -np.inf
    for t in thresholds:
        m = compute_metrics(y_true, prob, threshold=float(t), beta=beta)
        score = m["f1"]
        if score > best_score:
            best_score = score
            best = m
    return best


def find_best_fbeta_threshold(y_true, prob, thresholds, beta):
    best = None
    best_score = -np.inf
    for t in thresholds:
        m = compute_metrics(y_true, prob, threshold=float(t), beta=beta)
        score = m["f_beta"]
        if score > best_score:
            best_score = score
            best = m
    return best


def find_best_fbeta_constrained_threshold(y_true, prob, thresholds, beta, precision_floor):
    candidates = []
    for t in thresholds:
        m = compute_metrics(y_true, prob, threshold=float(t), beta=beta)
        if m["precision"] >= precision_floor:
            candidates.append(m)

    if not candidates:
        best = find_best_fbeta_threshold(y_true, prob, thresholds, beta)
        best = dict(best)
        best["constraint_met"] = False
        best["precision_floor"] = precision_floor
        return best

    # Maximize F-beta, then reduce FP/FN imbalance, then minimize FN, then maximize precision.
    best = sorted(
        candidates,
        key=lambda m: (-m["f_beta"], m["fp_fn_balance_gap"], m["fn"], -m["precision"])
    )[0]
    best = dict(best)
    best["constraint_met"] = True
    best["precision_floor"] = precision_floor
    return best


def threshold_sweep_summary(y_true, prob, beta, threshold_min, threshold_max, threshold_num, precision_floor):
    thresholds = np.linspace(threshold_min, threshold_max, threshold_num)
    best_f1 = find_best_f1_threshold(y_true, prob, thresholds, beta)
    best_fbeta = find_best_fbeta_threshold(y_true, prob, thresholds, beta)
    best_fbeta_constrained = find_best_fbeta_constrained_threshold(
        y_true, prob, thresholds, beta, precision_floor
    )
    return {
        "best_f1": best_f1,
        "best_fbeta": best_fbeta,
        "best_fbeta_constrained": best_fbeta_constrained,
    }


def build_pipe(params, random_state):
    model = BalancedRandomForestClassifier(
        random_state=random_state,
        replacement=True,
        bootstrap=True,
        sampling_strategy="auto",
        n_jobs=-1,
        max_samples=params["model__max_samples"],
        max_features=params["model__max_features"],
        max_leaf_nodes=params["model__max_leaf_nodes"],
        max_depth=params["model__max_depth"],
        min_samples_split=params["model__min_samples_split"],
        min_samples_leaf=params["model__min_samples_leaf"],
        criterion=params["model__criterion"],
        n_estimators=params["model__n_estimators"],
    )

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])
    return pipe


def grouped_train_cv_test_split(df, random_state):
    groups = df[GROUP_COL].values
    y = df["rose_merger_label"].values

    gss_outer = GroupShuffleSplit(
        n_splits=1,
        train_size=TRAIN_FRAC,
        random_state=random_state
    )
    train_idx, test_idx = next(gss_outer.split(df, y=y, groups=groups))
    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)

    groups_train = train_df[GROUP_COL].values
    y_train = train_df["rose_merger_label"].values

    gss_inner = GroupShuffleSplit(
        n_splits=1,
        test_size=CV_FRAC_OF_TRAIN,
        random_state=random_state
    )
    subtrain_idx, cv_idx = next(gss_inner.split(train_df, y=y_train, groups=groups_train))
    subtrain_df = train_df.iloc[subtrain_idx].copy().reset_index(drop=True)
    cv_df = train_df.iloc[cv_idx].copy().reset_index(drop=True)

    return subtrain_df, cv_df, test_df


def summarize(df, name):
    print(f"\n{name}")
    print(f"rows = {len(df)}")
    print(f"unique {GROUP_COL} = {df[GROUP_COL].nunique()}")
    print(f"rose_merger_label frac = {df['rose_merger_label'].mean():.4f}")


def check_group_leakage(*dfs):
    sets = [set(d[GROUP_COL].unique()) for d in dfs]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlap = len(sets[i] & sets[j])
            if overlap != 0:
                raise RuntimeError(f"Group leakage detected between split {i} and {j}: {overlap}")


def run_one_bin(df, bin_name, zmin, zmax, outdir, args):
    sub = df[(df["redshift"] >= zmin) & (df["redshift"] < zmax)].copy().reset_index(drop=True)

    if len(sub) == 0:
        print(f"\n{bin_name}: no rows")
        return

    subtrain_df, cv_df, test_df = grouped_train_cv_test_split(sub, random_state=args.random_state)

    summarize(sub, f"{bin_name} FULL")
    summarize(subtrain_df, f"{bin_name} SUBTRAIN")
    summarize(cv_df, f"{bin_name} CV")
    summarize(test_df, f"{bin_name} TEST")
    check_group_leakage(subtrain_df, cv_df, test_df)

    x_subtrain = subtrain_df[FEATURE_COLS]
    y_subtrain = subtrain_df["rose_merger_label"].astype(int).values

    x_cv = cv_df[FEATURE_COLS]
    y_cv = cv_df["rose_merger_label"].astype(int).values

    x_test = test_df[FEATURE_COLS]
    y_test = test_df["rose_merger_label"].astype(int).values

    sampled_params = list(ParameterSampler(PARAM_DIST, n_iter=args.n_trials, random_state=args.random_state))

    trial_rows = []
    best_pipe = None
    best_params = None
    best_f1 = -np.inf

    for t, params in enumerate(sampled_params, start=1):
        pipe = build_pipe(params, random_state=args.random_state)
        pipe.fit(x_subtrain, y_subtrain)

        cv_prob = pipe.predict_proba(x_cv)[:, 1]
        cv_default = compute_metrics(y_cv, cv_prob, threshold=0.5, beta=args.beta)
        cv_sweep = threshold_sweep_summary(
            y_cv, cv_prob,
            beta=args.beta,
            threshold_min=args.threshold_min,
            threshold_max=args.threshold_max,
            threshold_num=args.threshold_num,
            precision_floor=args.precision_floor,
        )

        if args.selection_objective == "f3":
            selection_score = cv_sweep["best_fbeta_constrained"]["f_beta"]
        else:
            selection_score = cv_sweep["best_f1"]["f1"]

        row = {
            "trial": t,
            **params,
            "selection_score": selection_score,
            "cv_default_precision": cv_default["precision"],
            "cv_default_recall": cv_default["recall"],
            "cv_default_f1": cv_default["f1"],
            "cv_default_f3": cv_default["f_beta"],
            "cv_default_roc_auc": cv_default["roc_auc"],
            "cv_default_pr_auc": cv_default["pr_auc"],
            "cv_best_f1": cv_sweep["best_f1"]["f1"],
            "cv_best_f1_threshold": cv_sweep["best_f1"]["threshold"],
            "cv_best_f3": cv_sweep["best_fbeta"]["f_beta"],
            "cv_best_f3_threshold": cv_sweep["best_fbeta"]["threshold"],
            "cv_best_f3_constrained": cv_sweep["best_fbeta_constrained"]["f_beta"],
            "cv_best_f3_constrained_threshold": cv_sweep["best_fbeta_constrained"]["threshold"],
            "cv_best_f3_constrained_precision": cv_sweep["best_fbeta_constrained"]["precision"],
            "cv_best_f3_constrained_recall": cv_sweep["best_fbeta_constrained"]["recall"],
            "cv_best_f3_constrained_constraint_met": cv_sweep["best_fbeta_constrained"]["constraint_met"],
        }
        trial_rows.append(row)

        if row["selection_score"] > best_f1:
            best_f1 = row["selection_score"]
            best_pipe = pipe
            best_params = params

    search_df = pd.DataFrame(trial_rows).sort_values(
        by=["selection_score", "cv_default_pr_auc", "cv_default_recall", "cv_default_precision"],
        ascending=[False, False, False, False]
    )

    # Re-fit best hyperparams on the full train set (subtrain + cv) before evaluating on test.
    # This gives the model access to more data and produces a stronger final model.
    train_df = pd.concat([subtrain_df, cv_df], ignore_index=True)
    x_train_full = train_df[FEATURE_COLS]
    y_train_full = train_df["rose_merger_label"].astype(int).values

    final_pipe = build_pipe(best_params, random_state=args.random_state)
    final_pipe.fit(x_train_full, y_train_full)

    cv_prob = best_pipe.predict_proba(x_cv)[:, 1]       # CV score from search pipe (subtrain fit)
    test_prob = final_pipe.predict_proba(x_test)[:, 1]  # Test score from full-train fit

    cv_sweep = threshold_sweep_summary(
        y_cv, cv_prob,
        beta=args.beta,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_num=args.threshold_num,
        precision_floor=args.precision_floor,
    )

    threshold_default = 0.5
    threshold_f1 = cv_sweep["best_f1"]["threshold"]
    threshold_f3_constrained = cv_sweep["best_fbeta_constrained"]["threshold"]

    cv_metrics_default = compute_metrics(y_cv, cv_prob, threshold=threshold_default, beta=args.beta)
    cv_metrics_f1 = compute_metrics(y_cv, cv_prob, threshold=threshold_f1, beta=args.beta)
    cv_metrics_f3 = compute_metrics(y_cv, cv_prob, threshold=threshold_f3_constrained, beta=args.beta)

    test_metrics_default = compute_metrics(y_test, test_prob, threshold=threshold_default, beta=args.beta)
    test_metrics_f1 = compute_metrics(y_test, test_prob, threshold=threshold_f1, beta=args.beta)
    test_metrics_f3 = compute_metrics(y_test, test_prob, threshold=threshold_f3_constrained, beta=args.beta)

    rf = final_pipe.named_steps["model"]   # importances from the full-train model
    feature_importance_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)

    bin_dir = os.path.join(outdir, bin_name)
    os.makedirs(bin_dir, exist_ok=True)

    search_df.to_csv(os.path.join(bin_dir, "model_search.csv"), index=False)
    feature_importance_df.to_csv(os.path.join(bin_dir, "feature_importance.csv"), index=False)

    subtrain_df.assign(split="subtrain").to_csv(os.path.join(bin_dir, "subtrain.csv"), index=False)
    cv_df.assign(split="cv").to_csv(os.path.join(bin_dir, "cv.csv"), index=False)
    test_df.assign(split="test").to_csv(os.path.join(bin_dir, "test.csv"), index=False)

    cv_pred = cv_df.copy()
    cv_pred["pred_prob"] = cv_prob
    cv_pred["pred_label_default_0p5"] = (cv_prob >= threshold_default).astype(int)
    cv_pred["pred_label_f1_opt"] = (cv_prob >= threshold_f1).astype(int)
    cv_pred["pred_label_f3_constrained"] = (cv_prob >= threshold_f3_constrained).astype(int)
    cv_pred["pred_label"] = cv_pred["pred_label_f3_constrained"]
    cv_pred.to_csv(os.path.join(bin_dir, "cv_predictions.csv"), index=False)

    test_pred = test_df.copy()
    test_pred["pred_prob"] = test_prob
    test_pred["pred_label_default_0p5"] = (test_prob >= threshold_default).astype(int)
    test_pred["pred_label_f1_opt"] = (test_prob >= threshold_f1).astype(int)
    test_pred["pred_label_f3_constrained"] = (test_prob >= threshold_f3_constrained).astype(int)
    test_pred["pred_label"] = test_pred["pred_label_f3_constrained"]
    test_pred.to_csv(os.path.join(bin_dir, "test_predictions.csv"), index=False)

    joblib.dump(final_pipe, os.path.join(bin_dir, "rf_model.joblib"))  # full-train fit

    metrics = {
        "bin_name": bin_name,
        "zmin": zmin,
        "zmax": zmax,
        "feature_cols": FEATURE_COLS,
        "selection_objective": args.selection_objective,
        "beta": args.beta,
        "precision_floor": args.precision_floor,
        "threshold_grid": {
            "min": args.threshold_min,
            "max": args.threshold_max,
            "num": args.threshold_num,
        },
        "best_params": best_params,
        "thresholds": {
            "default_0p5": threshold_default,
            "f1_opt_from_cv": threshold_f1,
            "f3_constrained_from_cv": threshold_f3_constrained,
            "f3_constraint_met_on_cv": cv_sweep["best_fbeta_constrained"]["constraint_met"],
        },
        "cv_metrics": {
            "default_0p5": cv_metrics_default,
            "f1_opt": cv_metrics_f1,
            "f3_constrained": cv_metrics_f3,
        },
        "test_metrics": {
            "default_0p5": test_metrics_default,
            "f1_opt": test_metrics_f1,
            "f3_constrained": test_metrics_f3,
        },
        "n_full": int(len(sub)),
        "n_subtrain": int(len(subtrain_df)),
        "n_cv": int(len(cv_df)),
        "n_test": int(len(test_df)),
    }

    with open(os.path.join(bin_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{bin_name} best params")
    print(best_params)
    print(f"{bin_name} thresholds")
    print(metrics["thresholds"])
    print(f"{bin_name} CV metrics (default, f1_opt, f3_constrained)")
    print(metrics["cv_metrics"])
    print(f"{bin_name} TEST metrics (default, f1_opt, f3_constrained)")
    print(metrics["test_metrics"])
    print(feature_importance_df.to_string(index=False))


def main():
    args = parse_args()
    requested_bands = BANDS if args.band.lower() == "all" else [args.band]

    for band in requested_bands:
        print(f"\n===== Running band {band} =====")
        in_csv = ROOT / f"dataset/pipeline/7-training_tables/{band}/training_table_{band}_morph_clean_strict.csv"
        outdir = ROOT / f"results/random_forest/{band}"
        os.makedirs(outdir, exist_ok=True)

        df = pd.read_csv(in_csv)

        # Merge in extra statmorph columns (MID, derived) from the QC CSV
        qc_csv = ROOT / f"dataset/pipeline/6-morphology_qc/{band}/statmorph_features_{band}_z3to5_clean_strict.csv"
        if os.path.exists(qc_csv):
            qc = pd.read_csv(qc_csv)
            available_extra = [c for c in ["subhalo", "snapshot"] + EXTRA_QC_COLS if c in qc.columns]
            qc_small = qc[available_extra].drop_duplicates(["subhalo", "snapshot"], keep="first")
            df = df.merge(qc_small, on=["subhalo", "snapshot"], how="left")
            print(f"Merged QC columns: {[c for c in EXTRA_QC_COLS if c in df.columns]}")

        # Only keep feature cols that actually exist in the merged dataframe
        actual_features = [c for c in FEATURE_COLS if c in df.columns]
        if actual_features != FEATURE_COLS:
            print(f"Warning: missing features {set(FEATURE_COLS) - set(actual_features)}, proceeding with {actual_features}")

        required_cols = actual_features + [GROUP_COL, "redshift",
                                           "timesincelast_major", "timeuntilnext_major",
                                           "timesincelast_minor", "timeuntilnext_minor"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Missing columns: {missing}")

        FEATURE_COLS[:] = actual_features   # update in-place so run_one_bin sees the right list
        band_df = make_rose_label(df)

        for bin_name, zmin, zmax in REDSHIFT_BINS:
            run_one_bin(band_df, bin_name, zmin, zmax, outdir, args)


if __name__ == "__main__":
    main()
