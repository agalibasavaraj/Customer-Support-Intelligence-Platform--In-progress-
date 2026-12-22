from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
from sklearn.pipeline import Pipeline

from customer_support_intelligence.ml.artifacts import model_artifact_paths


@dataclass(frozen=True)
class LoadedModel:
    pipeline: Pipeline
    metadata: dict
    artifact_path: Path


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float


def load_model(model_version: str, model_dir: Path) -> LoadedModel:
    paths = model_artifact_paths(model_dir, model_version)
    if paths.manifest.stat().st_size > 4096:
        raise ValueError(f"Model manifest is too large for version {model_version}")
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"format_version", "model_version", "sha256"}
        or type(manifest["format_version"]) is not int
        or manifest["format_version"] != 1
        or manifest["model_version"] != model_version
        or not isinstance(manifest["sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["sha256"])
    ):
        raise ValueError(f"Invalid model manifest for version {model_version}")
    expected_hash = manifest["sha256"]
    with paths.artifact.open("rb") as artifact_file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
        if not hmac.compare_digest(expected_hash, digest.hexdigest()):
            raise ValueError(
                f"Model artifact integrity check failed for version {model_version}"
            )
        artifact_file.seek(0)
        artifact = joblib.load(artifact_file)
    if not isinstance(artifact, dict) or set(artifact) != {"pipeline", "metadata"}:
        raise ValueError(f"Invalid model artifact format for version {model_version}")
    pipeline = artifact["pipeline"]
    metadata = artifact["metadata"]
    if not isinstance(pipeline, Pipeline) or not isinstance(metadata, dict):
        raise ValueError(f"Invalid model artifact contents for version {model_version}")
    if [name for name, _ in pipeline.steps] != ["tfidf", "classifier"]:
        raise ValueError("Model artifact must contain the TF-IDF and classifier pipeline")
    if metadata.get("model_version") != model_version:
        raise ValueError("Model metadata version does not match the manifest")
    return LoadedModel(pipeline, metadata, paths.artifact)

def _validate_texts(texts: Sequence[str]) -> list[str]:
    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of strings, not a single string")
    normalized = list(texts)
    if not normalized:
        raise ValueError("at least one utterance is required")
    for index, text in enumerate(normalized):
        if not isinstance(text, str):
            raise TypeError(f"utterance at index {index} must be a string")
        if not text.strip():
            raise ValueError(f"utterance at index {index} must not be blank")
    return normalized


def predict_intents(pipeline: Pipeline, texts: Sequence[str]) -> list[str]:
    valid_texts = _validate_texts(texts)
    return [str(label) for label in pipeline.predict(valid_texts)]


def predict_intent(pipeline: Pipeline, text: str) -> str:
    return predict_intents(pipeline, [text])[0]


def predict_intent_with_confidence(pipeline: Pipeline, text: str) -> IntentPrediction:
    valid_text = _validate_texts([text])[0]
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("Model pipeline does not support probability estimates")
    probabilities = pipeline.predict_proba([valid_text])
    if probabilities.shape != (1, len(pipeline.classes_)):
        raise RuntimeError("Model returned an unexpected probability matrix shape")
    best_index = int(probabilities[0].argmax())
    return IntentPrediction(
        intent=str(pipeline.classes_[best_index]),
        confidence=float(probabilities[0, best_index]),
    )

