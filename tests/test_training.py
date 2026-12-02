from types import SimpleNamespace

import pytest

from customer_support_intelligence.ml.evaluate import evaluate_model
from customer_support_intelligence.ml.predict import load_model, predict_intents
from customer_support_intelligence.ml.train import (
    TrainingConfig,
    stratified_validation_indices,
    train_model,
)


INTENTS = ("activate_my_card", "age_limit", "get_physical_card")


def training_records():
    return [
        SimpleNamespace(
            split="train",
            cleaned_text=f"{intent.replace('_', ' ')} example number {index}",
            intent=intent,
        )
        for intent in INTENTS
        for index in range(5)
    ]


def test_stratified_validation_split_is_reproducible():
    labels = [intent for intent in INTENTS for _ in range(5)]
    first = stratified_validation_indices(labels, validation_size=0.2, random_state=19)
    second = stratified_validation_indices(labels, validation_size=0.2, random_state=19)

    assert first == second
    train_indices, validation_indices = first
    assert not set(train_indices).intersection(validation_indices)
    assert len(validation_indices) == 3


def test_training_rejects_non_training_split(tmp_path):
    records = training_records()
    records[0].split = "test"
    with pytest.raises(ValueError, match="official training-split"):
        train_model(
            records,
            dataset_revision="revision",
            dataset_checksum="checksum",
            model_version="1.0.0",
            model_dir=tmp_path,
        )


def test_model_save_load_predictions_and_evaluation_are_consistent(tmp_path):
    result = train_model(
        training_records(),
        dataset_revision="revision-1",
        dataset_checksum="checksum-1",
        model_version="0.1.0-test",
        model_dir=tmp_path,
        config=TrainingConfig(
            random_state=7,
            validation_size=0.2,
            max_features=200,
            logistic_max_iter=300,
        ),
    )
    loaded = load_model("0.1.0-test", tmp_path)
    utterances = ["activate my card now", "age limit question"]

    assert predict_intents(result.pipeline, utterances) == predict_intents(
        loaded.pipeline, utterances
    )
    transformed = loaded.pipeline.named_steps["tfidf"].transform(utterances)
    assert str(transformed.dtype) == "float32"
    assert loaded.metadata["dataset_revision"] == "revision-1"
    assert loaded.metadata["training_config"]["random_state"] == 7
    assert loaded.metadata["validation_metrics"]["sample_count"] == 3
    assert {"joblib", "scipy", "numpy", "pandas", "scikit_learn"}.issubset(
        loaded.metadata["runtime_versions"]
    )
    metrics = evaluate_model(
        loaded.pipeline,
        ["activate my card"],
        ["activate_my_card"],
        class_labels=list(loaded.pipeline.named_steps["classifier"].classes_),
    )
    assert metrics["sample_count"] == 1
    assert len(metrics["confusion_matrix"]) == 3
    assert len(metrics["confusion_matrix"][0]) == 3

