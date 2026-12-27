"""Evaluation metrics for EuroSAT multi-class classification.

Primary benchmark metric: F1 Macro across all 10 land-use classes, complemented
by weighted F1, accuracy, per-class F1, support counts, and confusion matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import EUROSAT_CLASSES


@dataclass(frozen=True)
class EvaluationReport:
    """Structured multi-class classification evaluation report."""

    f1_macro: float
    f1_weighted: float
    accuracy: float
    per_class_f1: Dict[str, float]
    support_per_class: Dict[str, int]
    confusion_matrix: List[List[int]]


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] = EUROSAT_CLASSES,
) -> EvaluationReport:
    """Compute F1 Macro and complementary classification metrics.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        class_names: Ordered class label names.

    Returns:
        `EvaluationReport` containing F1 Macro, per-class F1, accuracy, and
        the full confusion matrix.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true shape {y_true_arr.shape} must match y_pred shape {y_pred_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Cannot compute classification metrics on empty predictions.")

    labels = list(range(len(class_names)))
    macro = float(
        f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)
    )
    weighted = float(
        f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)
    )
    per_class_values = f1_score(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    per_class_f1 = {
        class_names[i]: float(per_class_values[i]) for i in range(len(class_names))
    }
    support_per_class = {
        class_names[i]: int((y_true_arr == i).sum()) for i in range(len(class_names))
    }

    return EvaluationReport(
        f1_macro=macro,
        f1_weighted=weighted,
        accuracy=acc,
        per_class_f1=per_class_f1,
        support_per_class=support_per_class,
        confusion_matrix=cm.tolist(),
    )


class MacroF1Tracker:
    """Accumulator for streaming batch evaluation without retaining GPU tensors."""

    def __init__(self, class_names: Sequence[str] = EUROSAT_CLASSES) -> None:
        self.class_names = tuple(class_names)
        self._targets: List[int] = []
        self._predictions: List[int] = []

    def update(self, y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray) -> None:
        self._targets.extend(int(v) for v in np.asarray(y_true).ravel())
        self._predictions.extend(int(v) for v in np.asarray(y_pred).ravel())

    def reset(self) -> None:
        self._targets.clear()
        self._predictions.clear()

    def compute(self) -> EvaluationReport:
        return compute_classification_metrics(
            y_true=self._targets,
            y_pred=self._predictions,
            class_names=self.class_names,
        )
