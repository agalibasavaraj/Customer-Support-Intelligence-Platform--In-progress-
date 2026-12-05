"""FastEmbed integration for the verified BGE-small model artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from fastembed import TextEmbedding
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from sqlalchemy.orm import Session
from tokenizers import Encoding, Tokenizer

from customer_support_intelligence.db.embedding_repositories import (
    EmbeddingModelInput,
    EmbeddingPersistenceSummary,
    persist_chunk_embeddings,
)
from customer_support_intelligence.rag.chunking import (
    MAX_CHUNK_TOKENS,
    DocumentChunk,
    TextTokenizer,
)


BGE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_HF_REPOSITORY = "Qdrant/bge-small-en-v1.5-onnx-Q"
BGE_MODEL_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
BGE_MODEL_ARTIFACT = "model_optimized.onnx"
BGE_TOKENIZER_ARTIFACT = "tokenizer.json"
BGE_MODEL_ARTIFACT_SHA256 = "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"
BGE_TOKENIZER_ARTIFACT_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
BGE_EMBEDDING_DIMENSION = 384
_REVISION_PATTERN = re.compile(r"[0-9a-f]{40}\Z")
_SNAPSHOT_FILES = (
    "config.json",
    BGE_MODEL_ARTIFACT,
    "special_tokens_map.json",
    BGE_TOKENIZER_ARTIFACT,
    "tokenizer_config.json",
)
_ENCODER_LOAD_LOCK = Lock()


@dataclass(frozen=True)
class ArtifactFingerprint:
    filename: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class BGEModelManifest:
    model_name: str
    repository: str
    revision: str
    fastembed_version: str
    embedding_dimension: int
    model_artifact: ArtifactFingerprint
    tokenizer_artifact: ArtifactFingerprint
    model_manifest_sha256: str
    tokenizer_manifest_sha256: str


def _sha256_file(path: Path) -> tuple[str, int]:
    if not path.is_file():
        raise RuntimeError(f"Required model artifact is missing: {path.name}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as artifact:
        for block in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _manifest_sha256(payload: dict[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _artifact_fingerprint(model_dir: Path, filename: str) -> ArtifactFingerprint:
    path = model_dir / filename
    digest, size = _sha256_file(path)
    return ArtifactFingerprint(filename=filename, sha256=digest, size_bytes=size)


def _validate_snapshot_artifacts(
    snapshot_path: str | Path,
) -> tuple[Path, ArtifactFingerprint, ArtifactFingerprint]:
    model_dir = Path(snapshot_path).resolve(strict=True)
    revision = model_dir.name
    if (
        model_dir.parent.name != "snapshots"
        or not _REVISION_PATTERN.fullmatch(revision)
        or revision != BGE_MODEL_REVISION
    ):
        raise RuntimeError("Resolved BGE snapshot is not from the pinned revision")

    model_artifact = _artifact_fingerprint(model_dir, BGE_MODEL_ARTIFACT)
    tokenizer_artifact = _artifact_fingerprint(model_dir, BGE_TOKENIZER_ARTIFACT)
    if model_artifact.sha256 != BGE_MODEL_ARTIFACT_SHA256:
        raise RuntimeError("BGE model artifact SHA-256 does not match the pin")
    if tokenizer_artifact.sha256 != BGE_TOKENIZER_ARTIFACT_SHA256:
        raise RuntimeError("BGE tokenizer artifact SHA-256 does not match the pin")
    return model_dir, model_artifact, tokenizer_artifact


def _build_model_manifest(model: TextEmbedding) -> BGEModelManifest:
    inner_model = getattr(model, "model", None)
    model_dir_value = getattr(inner_model, "_model_dir", None)
    description = getattr(inner_model, "model_description", None)
    if model_dir_value is None or description is None:
        raise RuntimeError("FastEmbed did not expose the loaded model snapshot")

    model_dir, model_artifact, tokenizer_artifact = _validate_snapshot_artifacts(
        model_dir_value
    )
    revision = model_dir.name
    if getattr(description, "model_file", None) != BGE_MODEL_ARTIFACT:
        raise RuntimeError("FastEmbed selected an unexpected BGE model artifact")

    fastembed_version = version("fastembed")
    model_manifest_sha256 = _manifest_sha256(
        {
            "format": "csi-fastembed-model-manifest-v1",
            "model_name": BGE_MODEL_NAME,
            "repository": BGE_HF_REPOSITORY,
            "revision": revision,
            "fastembed_version": fastembed_version,
            "embedding_dimension": BGE_EMBEDDING_DIMENSION,
            "artifact": {
                "filename": model_artifact.filename,
                "sha256": model_artifact.sha256,
                "size_bytes": model_artifact.size_bytes,
            },
        }
    )
    tokenizer_manifest_sha256 = _manifest_sha256(
        {
            "format": "csi-fastembed-tokenizer-manifest-v1",
            "model_name": BGE_MODEL_NAME,
            "repository": BGE_HF_REPOSITORY,
            "revision": revision,
            "fastembed_version": fastembed_version,
            "artifact": {
                "filename": tokenizer_artifact.filename,
                "sha256": tokenizer_artifact.sha256,
                "size_bytes": tokenizer_artifact.size_bytes,
            },
        }
    )
    return BGEModelManifest(
        model_name=BGE_MODEL_NAME,
        repository=BGE_HF_REPOSITORY,
        revision=revision,
        fastembed_version=fastembed_version,
        embedding_dimension=BGE_EMBEDDING_DIMENSION,
        model_artifact=model_artifact,
        tokenizer_artifact=tokenizer_artifact,
        model_manifest_sha256=model_manifest_sha256,
        tokenizer_manifest_sha256=tokenizer_manifest_sha256,
    )


def _cache_root(cache_dir: str | Path | None) -> Path:
    if cache_dir is not None:
        if not isinstance(cache_dir, (str, Path)) or not str(cache_dir).strip():
            raise ValueError("cache_dir must be a non-empty path or None")
        return Path(cache_dir).expanduser()
    configured_cache = os.environ.get("FASTEMBED_CACHE_PATH")
    if configured_cache:
        return Path(configured_cache).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "fastembed" / "cache"
        return Path.home() / "AppData" / "Local" / "fastembed" / "cache"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    cache_base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return cache_base / "fastembed"


class FastEmbedTokenizer(TextTokenizer):
    """Chunking adapter over FastEmbed's own inference tokenizer."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.native_tokenizer = tokenizer
        truncation = tokenizer.truncation
        max_length = truncation.get("max_length") if truncation is not None else None
        if isinstance(max_length, bool) or not isinstance(max_length, int):
            raise RuntimeError(
                "FastEmbed tokenizer does not expose a finite truncation limit"
            )
        self.max_length = max_length

    def encode(self, text: str) -> Encoding:
        return self.native_tokenizer.encode(text)


class FastEmbedTextEncoder:
    """Tokenize and embed text through one verified FastEmbed model instance."""

    def __init__(
        self,
        model: TextEmbedding,
        *,
        threads: int = 1,
        batch_size: int = 8,
        cache_dir: Path | None = None,
    ) -> None:
        if model.model_name.lower() != BGE_MODEL_NAME.lower():
            raise ValueError(f"Expected FastEmbed model {BGE_MODEL_NAME}")

        native_tokenizer = getattr(model.model, "tokenizer", None)
        if not isinstance(native_tokenizer, Tokenizer):
            raise RuntimeError("FastEmbed did not expose its inference tokenizer")

        self.model = model
        self.threads = threads
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.tokenizer = FastEmbedTokenizer(native_tokenizer)
        if self.tokenizer.max_length < MAX_CHUNK_TOKENS:
            raise RuntimeError(
                f"Model tokenizer limit {self.tokenizer.max_length} is below "
                f"the chunk limit {MAX_CHUNK_TOKENS}"
            )
        if model.embedding_size != BGE_EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Expected {BGE_EMBEDDING_DIMENSION}-dimensional BGE embeddings"
            )
        self.manifest = _build_model_manifest(model)

    @property
    def persistence_model(self) -> EmbeddingModelInput:
        current_manifest = _build_model_manifest(self.model)
        if current_manifest != self.manifest:
            raise RuntimeError("Loaded BGE artifacts changed after model initialization")
        return EmbeddingModelInput(
            model_name=self.manifest.model_name,
            model_revision=self.manifest.revision,
            fastembed_version=self.manifest.fastembed_version,
            model_manifest_sha256=self.manifest.model_manifest_sha256,
            tokenizer_manifest_sha256=self.manifest.tokenizer_manifest_sha256,
            embedding_dimension=self.manifest.embedding_dimension,
            config={
                "providers": ["CPUExecutionProvider"],
                "threads": self.threads,
                "batch_size": self.batch_size,
                "repository": self.manifest.repository,
                "model_artifact": {
                    "filename": self.manifest.model_artifact.filename,
                    "sha256": self.manifest.model_artifact.sha256,
                    "size_bytes": self.manifest.model_artifact.size_bytes,
                },
                "tokenizer_artifact": {
                    "filename": self.manifest.tokenizer_artifact.filename,
                    "sha256": self.manifest.tokenizer_artifact.sha256,
                    "size_bytes": self.manifest.tokenizer_artifact.size_bytes,
                },
            },
        )

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> NDArray[np.float32]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise ValueError("texts must be a non-empty sequence of strings")
        if not texts:
            raise ValueError("texts must be a non-empty sequence of strings")
        effective_batch_size = self.batch_size if batch_size is None else batch_size
        if (
            isinstance(effective_batch_size, bool)
            or not isinstance(effective_batch_size, int)
            or effective_batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if self.model.model.tokenizer is not self.tokenizer.native_tokenizer:
            raise RuntimeError("FastEmbed inference tokenizer changed after initialization")

        values = list(texts)
        for text in values:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("each text must be non-empty")
            encoding = self.tokenizer.encode(text)
            if sum(encoding.attention_mask) > MAX_CHUNK_TOKENS:
                raise ValueError(
                    f"text exceeds the {MAX_CHUNK_TOKENS}-token embedding limit"
                )

        vectors = np.asarray(
            list(
                self.model.embed(
                    values,
                    batch_size=effective_batch_size,
                    parallel=None,
                )
            ),
            dtype=np.float32,
        )
        expected_shape = (len(values), BGE_EMBEDDING_DIMENSION)
        if vectors.shape != expected_shape:
            raise RuntimeError(
                f"FastEmbed returned shape {vectors.shape}; expected {expected_shape}"
            )
        if not np.isfinite(vectors).all():
            raise RuntimeError("FastEmbed returned non-finite embedding values")
        return vectors

    def persist_chunks(
        self,
        session: Session,
        chunks: Iterable[DocumentChunk],
        *,
        batch_size: int | None = None,
    ) -> EmbeddingPersistenceSummary:
        """Persist bounded batches; each successful repository call commits separately."""
        effective_batch_size = self.batch_size if batch_size is None else batch_size
        if (
            isinstance(effective_batch_size, bool)
            or not isinstance(effective_batch_size, int)
            or effective_batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Iterable):
            raise ValueError("chunks must be a non-empty iterable of DocumentChunk")

        model_input = self.persistence_model
        summaries: list[EmbeddingPersistenceSummary] = []
        current_batch: list[DocumentChunk] = []
        for chunk in chunks:
            if not isinstance(chunk, DocumentChunk):
                raise ValueError("each chunk must be a DocumentChunk")
            current_batch.append(chunk)
            if len(current_batch) == effective_batch_size:
                summaries.append(
                    self._persist_batch(
                        session,
                        model_input,
                        current_batch,
                        effective_batch_size,
                    )
                )
                current_batch = []
        if current_batch:
            summaries.append(
                self._persist_batch(
                    session,
                    model_input,
                    current_batch,
                    effective_batch_size,
                )
            )
        if not summaries:
            raise ValueError("chunks must be a non-empty iterable of DocumentChunk")

        return EmbeddingPersistenceSummary(
            model_id=summaries[0].model_id,
            inserted_chunks=sum(item.inserted_chunks for item in summaries),
            existing_chunks=sum(item.existing_chunks for item in summaries),
            inserted_embeddings=sum(item.inserted_embeddings for item in summaries),
            existing_embeddings=sum(item.existing_embeddings for item in summaries),
        )

    def _persist_batch(
        self,
        session: Session,
        model: EmbeddingModelInput,
        chunks: list[DocumentChunk],
        batch_size: int,
    ) -> EmbeddingPersistenceSummary:
        vectors = self.embed_texts(
            [chunk.text for chunk in chunks],
            batch_size=batch_size,
        )
        return persist_chunk_embeddings(session, model, chunks, vectors)


@lru_cache(maxsize=1)
def _load_cached_bge_encoder(
    allow_download: bool,
    cache_dir: str | None,
    threads: int,
    batch_size: int,
) -> FastEmbedTextEncoder:
    resolved_cache_dir = _cache_root(cache_dir)
    snapshot_path = snapshot_download(
        repo_id=BGE_HF_REPOSITORY,
        revision=BGE_MODEL_REVISION,
        cache_dir=str(resolved_cache_dir),
        allow_patterns=list(_SNAPSHOT_FILES),
        local_files_only=not allow_download,
    )
    snapshot_path, _, _ = _validate_snapshot_artifacts(snapshot_path)
    options: dict[str, Any] = {
        "model_name": BGE_MODEL_NAME,
        "threads": threads,
        "providers": ["CPUExecutionProvider"],
        "specific_model_path": str(snapshot_path),
        "local_files_only": True,
        "cache_dir": str(resolved_cache_dir),
    }
    model = TextEmbedding(**options)
    return FastEmbedTextEncoder(
        model,
        threads=threads,
        batch_size=batch_size,
        cache_dir=resolved_cache_dir,
    )


def load_bge_encoder(
    *,
    allow_download: bool = False,
    cache_dir: str | Path | None = None,
    threads: int = 1,
    batch_size: int = 8,
) -> FastEmbedTextEncoder:
    """Load the pinned BGE snapshot locally unless downloading is explicitly allowed."""
    if not isinstance(allow_download, bool):
        raise ValueError("allow_download must be a boolean")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if cache_dir is not None and (
        not isinstance(cache_dir, (str, Path)) or not str(cache_dir).strip()
    ):
        raise ValueError("cache_dir must be a non-empty path or None")

    normalized_cache_dir = str(Path(cache_dir).expanduser()) if cache_dir is not None else None
    with _ENCODER_LOAD_LOCK:
        return _load_cached_bge_encoder(
            allow_download,
            normalized_cache_dir,
            threads,
            batch_size,
        )
