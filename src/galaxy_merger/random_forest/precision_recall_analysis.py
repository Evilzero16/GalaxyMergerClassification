import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_RESULTS_ROOT = Path("results/random_forest")
DEFAULT_OUT_DIR = DEFAULT_RESULTS_ROOT / "precision_recall_analysis"
DEFAULT_THRESHOLDS = np.linspace(0.0, 1.0, 201)


def parse_csv_floats(value):
    return [float(v.strip()) for v in value.split(",") if v.strip()]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build full precision-recall threshold analysis from RF prediction CSVs."
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--threshold-min", type=float, default=0.0)
    parser.add_argument("--threshold-max", type=float, default=1.0)
    parser.add_argument("--threshold-num", type=int, default=201)
    parser.add_argument("--beta-values", type=parse_csv_floats, default=[1.0, 2.0, 3.0])
    parser.add_argument("--precision-floors", type=parse_csv_floats, default=[0.50, 0.70, 0.80])
    parser.add_argument("--recall-floors", type=parse_csv_floats, default=[0.50, 0.70, 0.80])
    parser.add_argument("--label-col", type=str, default="rose_merger_label")
    parser.add_argument("--prob-col", type=str, default="pred_prob")
    return parser.parse_args()


def confusion_counts(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def metric_row(y_true, prob, threshold, beta_values):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, pred)
    row = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "positive_rate": float(pred.mean()) if len(pred) else 0.0,
    }
    for beta in beta_values:
        label = f"f{int(beta)}" if float(beta).is_integer() else f"f_beta_{beta:g}"
        row[label] = float(fbeta_score(y_true, pred, beta=beta, zero_division=0))
    return row


def threshold_table(df, thresholds, beta_values, label_col, prob_col):
    y_true = df[label_col].astype(int).to_numpy()
    prob = df[prob_col].astype(float).to_numpy()
    rows = [metric_row(y_true, prob, threshold, beta_values) for threshold in thresholds]
    table = pd.DataFrame(rows)
    table["roc_auc"] = float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else np.nan
    table["pr_auc"] = float(average_precision_score(y_true, prob)) if len(np.unique(y_true)) > 1 else np.nan
    table["base_merger_rate"] = float(np.mean(y_true)) if len(y_true) else np.nan
    table["n"] = int(len(y_true))
    table["n_mergers"] = int(np.sum(y_true))
    return table


def select_max(table, metric, name):
    candidates = table.sort_values([metric, "recall", "precision"], ascending=[False, False, False])
    row = candidates.iloc[0].to_dict()
    row["operation_point"] = name
    row["selection_rule"] = f"maximize {metric} on CV"
    return row


def select_recall_at_precision(table, floor):
    eligible = table[table["precision"] >= floor]
    if eligible.empty:
        row = select_max(table, "precision", f"recall_at_precision_{floor:g}")
        row["selection_rule"] = f"no CV threshold reached precision >= {floor:g}; selected max precision"
        return row
    candidates = eligible.sort_values(["recall", "precision", "threshold"], ascending=[False, False, True])
    row = candidates.iloc[0].to_dict()
    row["operation_point"] = f"recall_at_precision_{floor:g}"
    row["selection_rule"] = f"maximize recall subject to CV precision >= {floor:g}"
    return row


def select_precision_at_recall(table, floor):
    eligible = table[table["recall"] >= floor]
    if eligible.empty:
        row = select_max(table, "recall", f"precision_at_recall_{floor:g}")
        row["selection_rule"] = f"no CV threshold reached recall >= {floor:g}; selected max recall"
        return row
    candidates = eligible.sort_values(["precision", "recall", "threshold"], ascending=[False, False, False])
    row = candidates.iloc[0].to_dict()
    row["operation_point"] = f"precision_at_recall_{floor:g}"
    row["selection_rule"] = f"maximize precision subject to CV recall >= {floor:g}"
    return row


def metric_at_threshold(table, threshold):
    idx = (table["threshold"] - threshold).abs().idxmin()
    return table.loc[idx].to_dict()


def select_cv_operating_points(cv_table, beta_values, precision_floors, recall_floors):
    rows = [metric_at_threshold(cv_table, 0.5)]
    rows[0]["operation_point"] = "default_0p5"
    rows[0]["selection_rule"] = "fixed threshold 0.5"

    rows.append(select_max(cv_table, "f1", "max_f1"))
    for beta in beta_values:
        label = f"f{int(beta)}" if float(beta).is_integer() else f"f_beta_{beta:g}"
        if label != "f1":
            rows.append(select_max(cv_table, label, f"max_{label}"))

    for floor in precision_floors:
        rows.append(select_recall_at_precision(cv_table, floor))
    for floor in recall_floors:
        rows.append(select_precision_at_recall(cv_table, floor))

    out = pd.DataFrame(rows)
    return out.drop_duplicates("operation_point", keep="first")


def discover_prediction_sets(results_root):
    for test_path in sorted(results_root.glob("*/z*/test_predictions.csv")):
        cv_path = test_path.with_name("cv_predictions.csv")
        if not cv_path.exists():
            continue
        variant = test_path.parent.parent.name
        zbin = test_path.parent.name
        yield variant, zbin, cv_path, test_path


def annotate(table, variant, zbin, split):
    table = table.copy()
    table.insert(0, "split", split)
    table.insert(0, "zbin", zbin)
    table.insert(0, "variant", variant)
    return table


def evaluate_operating_points(cv_ops, cv_table, test_table, variant, zbin):
    rows = []
    for _, cv_row in cv_ops.iterrows():
        threshold = float(cv_row["threshold"])
        cv_eval = metric_at_threshold(cv_table, threshold)
        test_eval = metric_at_threshold(test_table, threshold)

        for split, selected in [("cv", cv_eval), ("test", test_eval)]:
            selected = dict(selected)
            selected["variant"] = variant
            selected["zbin"] = zbin
            selected["split"] = split
            selected["operation_point"] = cv_row["operation_point"]
            selected["selection_rule"] = cv_row["selection_rule"]
            selected["selected_threshold_from_cv"] = threshold
            rows.append(selected)
    return pd.DataFrame(rows)


def make_recommendations(ops):
    test = ops[ops["split"] == "test"].copy()
    if test.empty:
        return pd.DataFrame()

    priority = [
        "max_f3",
        "recall_at_precision_0.5",
        "max_f2",
        "max_f1",
        "precision_at_recall_0.7",
        "default_0p5",
    ]
    rows = []
    for (variant, zbin), sub in test.groupby(["variant", "zbin"]):
        ranked = []
        for i, op_name in enumerate(priority):
            match = sub[sub["operation_point"] == op_name]
            if match.empty:
                continue
            row = match.iloc[0].copy()
            row["recommendation_rank"] = i + 1
            ranked.append(row)
        if ranked:
            rows.append(pd.DataFrame(ranked).sort_values("recommendation_rank").iloc[0])

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def plot_pr_curve(table, ops, out_path, title):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(table["recall"], table["precision"], linewidth=2)

    op_subset = ops[ops["split"] == "test"]
    for _, row in op_subset.iterrows():
        ax.scatter(row["recall"], row["precision"], s=35)
        ax.text(row["recall"], row["precision"], row["operation_point"], fontsize=7)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    thresholds = np.linspace(args.threshold_min, args.threshold_max, args.threshold_num)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = args.out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    sweep_tables = []
    op_tables = []

    for variant, zbin, cv_path, test_path in discover_prediction_sets(args.results_root):
        cv_df = pd.read_csv(cv_path)
        test_df = pd.read_csv(test_path)
        required_cols = {args.label_col, args.prob_col}
        for path, df in [(cv_path, cv_df), (test_path, test_df)]:
            missing = required_cols - set(df.columns)
            if missing:
                raise KeyError(f"{path} is missing required columns: {sorted(missing)}")

        cv_table = threshold_table(cv_df, thresholds, args.beta_values, args.label_col, args.prob_col)
        test_table = threshold_table(test_df, thresholds, args.beta_values, args.label_col, args.prob_col)
        cv_table = annotate(cv_table, variant, zbin, "cv")
        test_table = annotate(test_table, variant, zbin, "test")
        sweep_tables.extend([cv_table, test_table])

        cv_ops = select_cv_operating_points(
            cv_table,
            beta_values=args.beta_values,
            precision_floors=args.precision_floors,
            recall_floors=args.recall_floors,
        )
        ops = evaluate_operating_points(cv_ops, cv_table, test_table, variant, zbin)
        op_tables.append(ops)

        safe_name = f"{variant}_{zbin}".replace("/", "_")
        plot_pr_curve(
            test_table,
            ops,
            plot_dir / f"{safe_name}_test_pr_curve.png",
            title=f"{variant} {zbin} test precision-recall curve",
        )

    if not sweep_tables:
        raise RuntimeError(f"No prediction sets found under {args.results_root}")

    sweeps = pd.concat(sweep_tables, ignore_index=True)
    ops = pd.concat(op_tables, ignore_index=True) if op_tables else pd.DataFrame()
    recommendations = make_recommendations(ops)

    sweeps.to_csv(args.out_dir / "threshold_sweeps.csv", index=False)
    ops.to_csv(args.out_dir / "operating_points.csv", index=False)
    recommendations.to_csv(args.out_dir / "recommended_operating_points.csv", index=False)

    with (args.out_dir / "README.md").open("w") as f:
        f.write("# Precision-Recall Analysis\n\n")
        f.write("This directory is generated from saved RF prediction probabilities.\n\n")
        f.write("- `threshold_sweeps.csv`: every threshold for CV and test splits.\n")
        f.write("- `operating_points.csv`: CV-selected operating points evaluated on CV and test.\n")
        f.write("- `recommended_operating_points.csv`: first-pass science recommendation by variant/zbin.\n")
        f.write("- `plots/`: test precision-recall curves with selected operating points.\n\n")
        f.write("Recommended first-pass operating point priority: `max_f3`, then ")
        f.write("`recall_at_precision_0.5`, then `max_f2`, then `max_f1`.\n")

    print(f"Wrote precision-recall analysis to {args.out_dir}")


if __name__ == "__main__":
    main()
