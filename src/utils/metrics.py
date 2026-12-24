"""Classification metrics: Macro F1, Accuracy, Balanced Accuracy, Macro AUROC, ECE, Confusion Matrix."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over uniform confidence bins."""
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_samples = len(y_true)
    if n_samples == 0:
        return 0.0

    for idx in range(n_bins):
        low = bin_boundaries[idx]
        high = bin_boundaries[idx + 1]
        if idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            avg_conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin

    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 4,
) -> dict[str, Any]:
    """Compute primary and secondary multi-class classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    if y_prob_arr.ndim != 2 or y_prob_arr.shape[0] != y_true_arr.shape[0]:
        raise ValueError(
            f"Shape mismatch: y_true={y_true_arr.shape}, y_prob={y_prob_arr.shape}"
        )

    # Ensure valid probability rows for AUROC and ECE
    prob_clipped = np.clip(y_prob_arr, 1e-12, None)
    row_sums = prob_clipped.sum(axis=1, keepdims=True)
    prob_norm = prob_clipped / np.where(row_sums > 0.0, row_sums, 1.0)

    y_pred = np.argmax(prob_norm, axis=1)
    labels = list(range(num_classes))

    macro_f1 = float(
        f1_score(y_true_arr, y_pred, labels=labels, average="macro", zero_division=0)
    )
    accuracy = float(accuracy_score(y_true_arr, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true_arr, y_pred))
    per_class_f1 = [
        float(v)
        for v in f1_score(
            y_true_arr, y_pred, labels=labels, average=None, zero_division=0
        )
    ]
    per_class_precision = [
        float(v)
        for v in precision_score(
            y_true_arr, y_pred, labels=labels, average=None, zero_division=0
        )
    ]
    per_class_recall = [
        float(v)
        for v in recall_score(
            y_true_arr, y_pred, labels=labels, average=None, zero_division=0
        )
    ]
    cm = confusion_matrix(y_true_arr, y_pred, labels=labels).tolist()
    ece = compute_ece(y_true_arr, prob_norm, n_bins=15)

    try:
        macro_auroc = float(
            roc_auc_score(
                y_true_arr,
                prob_norm,
                multi_class="ovr",
                average="macro",
                labels=labels,
            )
        )
    except ValueError:
        macro_auroc = float("nan")

    return {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_auroc": macro_auroc,
        "ece": ece,
        "per_class_f1": per_class_f1,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
    }
