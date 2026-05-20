import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path.cwd() / "results/random_forest"
OUT_DIR = ROOT / "compiled"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROSE_F1 = {
    "z3p0_3p5": 0.52,
    "z3p5_4p0": 0.54,
    "z4p0_5p0": 0.63,
}

ZBIN_LABELS = {
    "z3p0_3p5": "z = 3.0-3.5",
    "z3p5_4p0": "z = 3.5-4.0",
    "z4p0_5p0": "z = 4.0-5.0",
}


def flatten_metrics_rows(metrics_type, payload, band, zbin, op_name):
    row = {
        "metrics_type": metrics_type,
        "band": band,
        "zbin": zbin,
        "operation_point": op_name,
        "rose_f1": ROSE_F1.get(zbin, np.nan),
    }
    row.update(payload)
    return row


def collect_metrics():
    test_rows = []
    cv_rows = []
    model_rows = []

    for metrics_path in sorted(ROOT.glob("*/z*/metrics.json")):
        band = metrics_path.parent.parent.name
        zbin = metrics_path.parent.name

        with metrics_path.open("r") as f:
            m = json.load(f)

        model_rows.append({
            "band": band,
            "zbin": zbin,
            "selection_objective": m.get("selection_objective", "legacy"),
            "beta": m.get("beta", np.nan),
            "precision_floor": m.get("precision_floor", np.nan),
            "n_full": m.get("n_full", np.nan),
            "n_subtrain": m.get("n_subtrain", np.nan),
            "n_cv": m.get("n_cv", np.nan),
            "n_test": m.get("n_test", np.nan),
            "threshold_default_0p5": m.get("thresholds", {}).get("default_0p5", 0.5),
            "threshold_f1_opt_from_cv": m.get("thresholds", {}).get("f1_opt_from_cv", np.nan),
            "threshold_f3_constrained_from_cv": m.get("thresholds", {}).get("f3_constrained_from_cv", np.nan),
            "f3_constraint_met_on_cv": m.get("thresholds", {}).get("f3_constraint_met_on_cv", np.nan),
        })

        test_metrics = m.get("test_metrics", {})
        cv_metrics = m.get("cv_metrics", {})

        # New schema: {op_name: {metric payload}}
        if isinstance(test_metrics, dict) and any(isinstance(v, dict) for v in test_metrics.values()):
            for op_name, payload in test_metrics.items():
                if isinstance(payload, dict):
                    test_rows.append(flatten_metrics_rows("test", payload, band, zbin, op_name))
            for op_name, payload in cv_metrics.items():
                if isinstance(payload, dict):
                    cv_rows.append(flatten_metrics_rows("cv", payload, band, zbin, op_name))
        else:
            # Legacy fallback
            if isinstance(test_metrics, dict) and "f1" in test_metrics:
                test_rows.append(flatten_metrics_rows("test", test_metrics, band, zbin, "legacy"))
            if isinstance(cv_metrics, dict) and "f1" in cv_metrics:
                cv_rows.append(flatten_metrics_rows("cv", cv_metrics, band, zbin, "legacy"))

    test_df = pd.DataFrame(test_rows)
    cv_df = pd.DataFrame(cv_rows)
    model_df = pd.DataFrame(model_rows)
    return test_df, cv_df, model_df


def save_tables(test_df, cv_df, model_df):
    test_csv = OUT_DIR / "test_metrics_long.csv"
    cv_csv = OUT_DIR / "cv_metrics_long.csv"
    model_csv = OUT_DIR / "model_summary.csv"

    test_df.to_csv(test_csv, index=False)
    cv_df.to_csv(cv_csv, index=False)
    model_df.to_csv(model_csv, index=False)

    # Focus table for the professor: test metrics at key operating points.
    key_ops = ["default_0p5", "f1_opt", "f3_constrained"]
    focus = test_df[test_df["operation_point"].isin(key_ops)].copy()
    focus_cols = [
        "band", "zbin", "operation_point",
        "threshold", "precision", "recall", "f1", "f_beta",
        "fp", "fn", "tp", "tn", "fnr", "fpr", "fp_fn_balance_gap",
        "roc_auc", "pr_auc", "rose_f1",
    ]
    focus = focus[[c for c in focus_cols if c in focus.columns]]
    focus.sort_values(["zbin", "operation_point", "f1"], ascending=[True, True, False], inplace=True)
    focus.to_csv(OUT_DIR / "test_metrics_focus.csv", index=False)

    # Best-band summary by zbin for each operation point.
    best_rows = []
    for op in key_ops:
        sub = focus[focus["operation_point"] == op]
        if sub.empty:
            continue
        idx = sub.groupby("zbin")["f1"].idxmax()
        best = sub.loc[idx].copy()
        best["delta_f1_vs_rose"] = best["f1"] - best["rose_f1"]
        best["selection"] = f"best_f1_{op}"
        best_rows.append(best)

        idx_f3 = sub.groupby("zbin")["f_beta"].idxmax()
        best_f3 = sub.loc[idx_f3].copy()
        best_f3["delta_f1_vs_rose"] = best_f3["f1"] - best_f3["rose_f1"]
        best_f3["selection"] = f"best_f3_{op}"
        best_rows.append(best_f3)

    if best_rows:
        best_df = pd.concat(best_rows, ignore_index=True)
        best_df.to_csv(OUT_DIR / "best_vs_rose_summary.csv", index=False)
    else:
        best_df = pd.DataFrame()

    # Markdown summary
    md_path = OUT_DIR / "summary.md"
    with md_path.open("w") as f:
        f.write("# RF Results Summary\n\n")
        f.write("## Files\n")
        f.write(f"- Test long table: `{test_csv}`\n")
        f.write(f"- CV long table: `{cv_csv}`\n")
        f.write(f"- Model summary: `{model_csv}`\n")
        f.write(f"- Focus table: `{OUT_DIR / 'test_metrics_focus.csv'}`\n")
        if not best_df.empty:
            f.write(f"- Best vs Rose: `{OUT_DIR / 'best_vs_rose_summary.csv'}`\n")
        f.write("\n## Best vs Rose (F1)\n")
        if not best_df.empty:
            best_show = best_df[[
                "selection", "zbin", "band", "operation_point", "f1", "f_beta",
                "precision", "recall", "fp", "fn", "delta_f1_vs_rose"
            ]].sort_values(["selection", "zbin"])
            f.write("```csv\n")
            f.write(best_show.to_csv(index=False))
            f.write("```\n")
        else:
            f.write("No data found.\n")

    return focus, best_df


def plot_metric_by_band(focus, operation_point, metric_col, rose_overlay=False, filename="plot.png", title=""):
    sub = focus[focus["operation_point"] == operation_point].copy()
    if sub.empty:
        return

    zbins = [z for z in ["z3p0_3p5", "z3p5_4p0", "z4p0_5p0"] if z in sub["zbin"].unique()]
    bands = sorted(sub["band"].unique())

    fig, axes = plt.subplots(1, len(zbins), figsize=(6 * len(zbins), 5), sharey=True)
    if len(zbins) == 1:
        axes = [axes]

    for ax, z in zip(axes, zbins):
        zsub = sub[sub["zbin"] == z].set_index("band").reindex(bands)
        values = zsub[metric_col].values
        ax.bar(bands, values)
        ax.set_title(ZBIN_LABELS.get(z, z))
        ax.set_xlabel("Band")
        ax.tick_params(axis="x", rotation=45)
        if rose_overlay and metric_col == "f1":
            rose = ROSE_F1.get(z)
            if rose is not None:
                ax.axhline(rose, linestyle="--", color="red", label=f"Rose F1={rose:.2f}")
                ax.legend()

    axes[0].set_ylabel(metric_col.upper())
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall(focus, operation_point, filename="precision_recall.png"):
    sub = focus[focus["operation_point"] == operation_point].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    for zbin in sorted(sub["zbin"].unique()):
        zsub = sub[sub["zbin"] == zbin]
        ax.scatter(zsub["recall"], zsub["precision"], label=ZBIN_LABELS.get(zbin, zbin), s=60)
        for _, row in zsub.iterrows():
            ax.text(row["recall"], row["precision"], row["band"], fontsize=8)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall by Band ({operation_point})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fp_fn(focus, operation_point, filename="fp_fn_counts.png"):
    sub = focus[focus["operation_point"] == operation_point].copy()
    if sub.empty:
        return
    sub = sub.sort_values(["zbin", "band"])
    labels = [f"{r.band}-{r.zbin}" for r in sub.itertuples()]
    x = np.arange(len(labels))
    w = 0.4

    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.55), 5))
    ax.bar(x - w / 2, sub["fp"].values, width=w, label="FP")
    ax.bar(x + w / 2, sub["fn"].values, width=w, label="FN")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right")
    ax.set_ylabel("Count")
    ax.set_title(f"FP/FN Counts ({operation_point})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    test_df, cv_df, model_df = collect_metrics()
    if test_df.empty:
        raise RuntimeError(f"No metrics found under {ROOT}")

    focus, _ = save_tables(test_df, cv_df, model_df)

    plot_metric_by_band(
        focus,
        operation_point="f1_opt",
        metric_col="f1",
        rose_overlay=True,
        filename="f1_by_band_f1_opt_vs_rose.png",
        title="Test F1 by Band (F1-Optimized Threshold, with Rose F1 Benchmark)",
    )
    plot_metric_by_band(
        focus,
        operation_point="f3_constrained",
        metric_col="f_beta",
        rose_overlay=False,
        filename="f3_by_band_f3_constrained.png",
        title="Test F3 by Band (F3-Constrained Threshold)",
    )
    plot_metric_by_band(
        focus,
        operation_point="f3_constrained",
        metric_col="f1",
        rose_overlay=True,
        filename="f1_by_band_f3_constrained_vs_rose.png",
        title="Test F1 by Band (F3-Constrained Threshold, with Rose F1 Benchmark)",
    )
    plot_precision_recall(
        focus,
        operation_point="f3_constrained",
        filename="precision_recall_f3_constrained.png",
    )
    plot_fp_fn(
        focus,
        operation_point="f3_constrained",
        filename="fp_fn_counts_f3_constrained.png",
    )

    print(f"Compiled results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
