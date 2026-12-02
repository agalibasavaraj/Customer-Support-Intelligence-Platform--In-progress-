from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


_MODEL_VERSION_PATTERN = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?\Z"
)


@dataclass(frozen=True)
class ModelArtifactPaths:
    directory: Path
    artifact: Path
    manifest: Path


def validate_model_version(model_version: str) -> str:
    if not isinstance(model_version, str) or not _MODEL_VERSION_PATTERN.fullmatch(
        model_version
    ):
        raise ValueError(
            "model version must match MAJOR.MINOR.PATCH with an optional "
            "alphanumeric prerelease suffix"
        )
    return model_version


def resolve_managed_path(directory: Path, filename: str) -> Path:
    root = Path(directory).resolve()
    resolved = (root / filename).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path must remain inside managed directory: {directory}") from exc
    return resolved


def model_artifact_paths(directory: Path, model_version: str) -> ModelArtifactPaths:
    version = validate_model_version(model_version)
    root = Path(directory).resolve()
    return ModelArtifactPaths(
        directory=root,
        artifact=resolve_managed_path(root, f"{version}.joblib"),
        manifest=resolve_managed_path(root, f"{version}.manifest.json"),
    )


def evaluation_report_path(
    directory: Path,
    model_version: str,
    split: str,
    run_id: int,
) -> Path:
    version = validate_model_version(model_version)
    if split not in {"validation", "test"}:
        raise ValueError("evaluation split must be validation or test")
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id < 1:
        raise ValueError("run_id must be a positive integer")
    return resolve_managed_path(
        directory,
        f"{version}.{split}.run-{run_id}.json",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
