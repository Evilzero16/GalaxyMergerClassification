# Precision-Recall Analysis Plan

Galaxy merger classification is imbalanced, so the decision threshold matters as much as the classifier family. A fixed `0.5` threshold can hide the tradeoff between clean merger samples and complete merger recovery.

## Primary Question

The analysis should answer: which operating point is appropriate for the scientific use case?

- Clean merger sample: prioritize precision.
- Complete merger recovery: prioritize recall.
- Balanced reporting: use F1.
- Recall-weighted reporting: use F2 or F3.

## Recommended Workflow

1. Train the random forest model and save class probabilities.
2. Sweep probability thresholds from `0.0` to `1.0`.
3. Compute precision, recall, F1, F2, F3, false positives, false negatives, ROC-AUC, and PR-AUC at each threshold.
4. Select thresholds only on the CV split.
5. Evaluate the selected thresholds once on the held-out test split.
6. Report multiple operating points, not one score.

## Operating Points

- `default_0p5`: fixed probability threshold.
- `max_f1`: balanced precision-recall threshold selected on CV.
- `max_f2`: recall-weighted threshold selected on CV.
- `max_f3`: strongly recall-weighted threshold selected on CV.
- `recall_at_precision_0.5`: highest recall while keeping CV precision at least 0.5.
- `recall_at_precision_0.7`: higher-confidence merger sample.
- `recall_at_precision_0.8`: conservative clean-sample threshold.
- `precision_at_recall_0.7`: best precision while retaining at least 70% recall.

## Model Comparison

Do not start by replacing the random forest. First make the random forest threshold analysis rigorous. Then compare tabular models using the same split and the same operating-point logic:

- logistic regression: simple linear baseline;
- random forest with class weights: standard non-balanced RF baseline;
- balanced random forest: current main morphology baseline;
- extra trees: higher-variance tree ensemble comparison;
- gradient boosting or histogram gradient boosting: strong tabular baseline.

The CNN/DeepMerge branch should be compared later using the same precision-recall operating-point table, not only accuracy or F1.

## Current Recommendation

For professor-facing discussion, use `max_f3` or `recall_at_precision_0.5` as the first scientific operating point because missed mergers are costly. Also report `max_f1` for balanced comparison with Rose et al.-style F1 reporting.
