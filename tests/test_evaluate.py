import pytest

from customer_support_intelligence.ml.evaluate import evaluate_predictions
from customer_support_intelligence.data.labels import BANKING77_INTENTS


def test_evaluation_returns_metrics_report_and_confusion_matrix():
    result = evaluate_predictions(
        ["activate_my_card", "age_limit"],
        ["activate_my_card", "activate_my_card"],
        labels=["activate_my_card", "age_limit"],
    )

    assert result["sample_count"] == 2
    assert result["accuracy"] == 0.5
    assert result["macro_f1"] >= 0
    assert len(result["confusion_matrix"]) == 2
    assert "age_limit" in result["classification_report"]


def test_evaluation_rejects_empty_or_mismatched_results():
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_predictions([], [])
    with pytest.raises(ValueError, match="same number"):
        evaluate_predictions(["activate_my_card"], [])


def test_banking77_report_contains_every_class_and_full_confusion_matrix():
    labels = sorted(BANKING77_INTENTS)
    result = evaluate_predictions(labels, labels, labels=labels)

    per_class = {
        key: value
        for key, value in result["classification_report"].items()
        if key not in {"accuracy", "macro avg", "weighted avg"}
    }
    assert len(per_class) == 77
    assert all(label in per_class for label in labels)
    assert len(result["confusion_matrix"]) == 77
    assert all(len(row) == 77 for row in result["confusion_matrix"])

