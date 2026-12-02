import json

import joblib
import pytest
from sklearn.pipeline import Pipeline

from customer_support_intelligence.ml.artifacts import (
    evaluation_report_path,
    model_artifact_paths,
    sha256_file,
    validate_model_version,
)
from customer_support_intelligence.ml.predict import load_model
from customer_support_intelligence.ml.train import save_model


VERSION = "1.2.3"


@pytest.mark.parametrize(
    "version",
    [
        "../outside",
        "..\\outside",
        "C:\\outside",
        "1.2",
        "1.2.3/../../outside",
        "1.2.3;touch",
    ],
)
def test_model_versions_reject_paths_and_invalid_characters(version):
    with pytest.raises(ValueError):
        validate_model_version(version)


def test_model_and_report_paths_stay_under_managed_directory(tmp_path):
    paths = model_artifact_paths(tmp_path, VERSION)
    report = evaluation_report_path(tmp_path, VERSION, "test", 4)

    assert paths.artifact.parent == tmp_path.resolve()
    assert paths.manifest.parent == tmp_path.resolve()
    assert report.parent == tmp_path.resolve()


def test_load_model_rejects_missing_artifact_or_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(VERSION, tmp_path)

    paths = model_artifact_paths(tmp_path, VERSION)
    paths.directory.mkdir(parents=True, exist_ok=True)
    paths.artifact.write_bytes(b"not a model")
    with pytest.raises(FileNotFoundError):
        load_model(VERSION, tmp_path)


def test_load_model_rejects_artifact_modified_after_manifest(tmp_path):
    pipeline = Pipeline([("tfidf", object()), ("classifier", object())])
    save_model(pipeline, {"model_version": VERSION}, tmp_path, VERSION)
    paths = model_artifact_paths(tmp_path, VERSION)
    with paths.artifact.open("ab") as artifact:
        artifact.write(b"modified")

    with pytest.raises(ValueError, match="integrity check failed"):
        load_model(VERSION, tmp_path)


def test_load_model_rejects_invalid_serialized_contents_with_valid_hash(tmp_path):
    paths = model_artifact_paths(tmp_path, VERSION)
    paths.directory.mkdir(parents=True, exist_ok=True)
    joblib.dump({"unexpected": "content"}, paths.artifact)
    paths.manifest.write_text(
        json.dumps(
            {
                "format_version": 1,
                "model_version": VERSION,
                "sha256": sha256_file(paths.artifact),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid model artifact format"):
        load_model(VERSION, tmp_path)

