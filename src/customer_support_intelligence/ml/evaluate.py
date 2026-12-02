from __future__ import annotations

from typing import Any, Sequence

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    if len(y_true) == 0:
        raise ValueError("evaluation data must not be empty")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same number of rows")
    class_labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    return {
        "sample_count": len(y_true),
        "labels": class_labels,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=class_labels, average="weighted", zero_division=0)
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=class_labels
        ).tolist(),
    }


def evaluate_model(
    pipeline: Pipeline,
    texts: Sequence[str],
    labels: Sequence[str],
    class_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same number of rows")
    if len(texts) == 0:
        raise ValueError("evaluation data must not be empty")
    predictions = pipeline.predict(list(texts))
    return evaluate_predictions(labels, predictions, class_labels)

