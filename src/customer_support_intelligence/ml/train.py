from __future__ import annotations

import json
import os
import platform
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from customer_support_intelligence.ml.artifacts import (
    ModelArtifactPaths,
    model_artifact_paths,
    sha256_file,
    validate_model_version,
)
from customer_support_intelligence.ml.evaluate import evaluate_model
from customer_support_intelligence.ml.features import build_tfidf_vectorizer


@dataclass(frozen=True)
class TrainingConfig:
    random_state: int = 42
    validation_size: float = 0.2
    max_features: int = 50_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1
    logistic_max_iter: int = 1_000
    logistic_solver: str = "lbfgs"

    def __post_init__(self) -> None:
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1")
        if self.logistic_max_iter < 1:
            raise ValueError("logistic_max_iter must be positive")


@dataclass(frozen=True)
class TrainingResult:
    pipeline: Pipeline
    metadata: dict[str, Any]
    artifact_path: Path


def stratified_validation_indices(
    labels: Sequence[str],
    validation_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[int], list[int]]:
    if len(labels) < 2:
        raise ValueError("at least two training examples are required")
    indices = np.arange(len(labels))
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_state,
        stratify=np.asarray(labels),
    )
    return train_indices.tolist(), validation_indices.tolist()


def build_pipeline(config: TrainingConfig) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                build_tfidf_vectorizer(
                    max_features=config.max_features,
                    ngram_range=config.ngram_range,
                    min_df=config.min_df,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=config.logistic_max_iter,
                    random_state=config.random_state,
                    solver=config.logistic_solver,
                ),
            ),
        ]
    )


def save_model(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    model_dir: Path,
    model_version: str,
) -> ModelArtifactPaths:
    paths = model_artifact_paths(model_dir, model_version)
    paths.directory.mkdir(parents=True, exist_ok=True)
    if paths.artifact.exists() or paths.manifest.exists():
        raise FileExistsError(
            f"Model version already exists; choose a new version: {model_version}"
        )
    if not isinstance(pipeline, Pipeline) or [
        name for name, _ in pipeline.steps
    ] != ["tfidf", "classifier"]:
        raise ValueError("Only the TF-IDF and classifier Pipeline can be saved")
    if metadata.get("model_version") != model_version:
        raise ValueError("Model metadata version does not match the artifact version")

    temporary_artifact: Path | None = None
    temporary_manifest: Path | None = None
    artifact_published = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{model_version}.",
            suffix=".joblib.tmp",
            dir=paths.directory,
            delete=False,
        ) as artifact_file:
            temporary_artifact = Path(artifact_file.name)
            joblib.dump(
                {"pipeline": pipeline, "metadata": metadata},
                artifact_file,
            )
            artifact_file.flush()
            os.fsync(artifact_file.fileno())

        manifest = {
            "format_version": 1,
            "model_version": model_version,
            "sha256": sha256_file(temporary_artifact),
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{model_version}.",
            suffix=".manifest.tmp",
            dir=paths.directory,
            delete=False,
        ) as manifest_file:
            temporary_manifest = Path(manifest_file.name)
            json.dump(manifest, manifest_file, sort_keys=True)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())

        os.link(temporary_artifact, paths.artifact)
        artifact_published = True
        os.link(temporary_manifest, paths.manifest)
        return paths
    except Exception:
        if artifact_published and not paths.manifest.exists():
            paths.artifact.unlink(missing_ok=True)
        raise
    finally:
        if temporary_artifact is not None:
            temporary_artifact.unlink(missing_ok=True)
        if temporary_manifest is not None:
            temporary_manifest.unlink(missing_ok=True)


def train_model(
    records: Sequence[Any],
    dataset_revision: str,
    dataset_checksum: str,
    model_version: str,
    model_dir: Path,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    validate_model_version(model_version)
    training_config = config or TrainingConfig()
    if not records:
        raise ValueError("training records must not be empty")
    if any(record.split != "train" for record in records):
        raise ValueError("training accepts official training-split records only")

    texts = [record.cleaned_text for record in records]
    labels = [record.intent for record in records]
    train_indices, validation_indices = stratified_validation_indices(
        labels,
        validation_size=training_config.validation_size,
        random_state=training_config.random_state,
    )
    pipeline = build_pipeline(training_config)
    pipeline.fit(
        [texts[index] for index in train_indices],
        [labels[index] for index in train_indices],
    )
    validation_metrics = evaluate_model(
        pipeline,
        [texts[index] for index in validation_indices],
        [labels[index] for index in validation_indices],
        class_labels=sorted(set(labels)),
    )
    metadata: dict[str, Any] = {
        "model_version": model_version,
        "dataset_name": "Banking77",
        "dataset_revision": dataset_revision,
        "dataset_checksum": dataset_checksum,
        "training_config": asdict(training_config),
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "training_row_count": len(train_indices),
        "validation_row_count": len(validation_indices),
        "training_indices": train_indices,
        "validation_indices": validation_indices,
        "validation_metrics": validation_metrics,
    }
    paths = save_model(pipeline, metadata, model_dir, model_version)
    return TrainingResult(pipeline, metadata, paths.artifact)

