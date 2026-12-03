from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from customer_support_intelligence.db.models import (
    ChunkEmbeddingRecord,
    EmbeddingModelRecord,
    KnowledgeChunkRecord,
    KnowledgeDocumentRecord,
    KnowledgeDocumentRevisionRecord,
)
from customer_support_intelligence.rag.chunking import DocumentChunk, _chunk_digest


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_VECTOR_FORMAT = "float32-le"
_UNIQUE_CONSTRAINTS = {
    "uq_embedding_model_identity",
    "uq_knowledge_chunk_sha256",
    "uq_knowledge_chunk_revision_index",
    "uq_chunk_embedding_chunk_model",
}


@dataclass(frozen=True)
class EmbeddingModelInput:
    model_name: str
    model_revision: str
    fastembed_version: str
    model_manifest_sha256: str
    tokenizer_manifest_sha256: str
    embedding_dimension: int
    config: Mapping[str, Any]
    vector_format: str = _VECTOR_FORMAT


@dataclass(frozen=True)
class EmbeddingPersistenceSummary:
    model_id: int
    inserted_chunks: int
    existing_chunks: int
    inserted_embeddings: int
    existing_embeddings: int


@dataclass(frozen=True)
class StoredChunkEmbedding:
    model_id: int
    chunk_id: str
    document_id: int
    revision_id: int
    source_path: str
    heading_breadcrumb: str | None
    chunk_index: int
    text: str
    character_count: int
    token_count: int
    vector: NDArray[np.float32]


class EmbeddingConflictError(RuntimeError):
    pass


class ConcurrentEmbeddingWriteError(EmbeddingConflictError):
    pass


class StoredEmbeddingIntegrityError(RuntimeError):
    pass


def _validate_model(model: EmbeddingModelInput) -> str:
    if not isinstance(model, EmbeddingModelInput):
        raise ValueError("model must be an EmbeddingModelInput")
    for field, value in (
        ("model_name", model.model_name),
        ("model_revision", model.model_revision),
        ("fastembed_version", model.fastembed_version),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be non-empty text")
    if not isinstance(model.model_manifest_sha256, str) or not _SHA256.fullmatch(
        model.model_manifest_sha256
    ):
        raise ValueError("model_manifest_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(model.tokenizer_manifest_sha256, str) or not _SHA256.fullmatch(
        model.tokenizer_manifest_sha256
    ):
        raise ValueError(
            "tokenizer_manifest_sha256 must be a lowercase SHA-256 digest"
        )
    if (
        isinstance(model.embedding_dimension, bool)
        or not isinstance(model.embedding_dimension, int)
        or model.embedding_dimension < 1
    ):
        raise ValueError("embedding_dimension must be a positive integer")
    if model.vector_format != _VECTOR_FORMAT:
        raise ValueError(f"vector_format must be {_VECTOR_FORMAT!r}")
    if not isinstance(model.config, Mapping):
        raise ValueError("config must be a JSON-serializable mapping")
    try:
        return json.dumps(
            model.config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("config must be a JSON-serializable mapping") from exc


def _validate_chunks(chunks: Sequence[DocumentChunk]) -> tuple[DocumentChunk, ...]:
    if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
        raise ValueError("chunks must be a non-empty sequence")
    records = tuple(chunks)
    if not records:
        raise ValueError("embedding batch must not be empty")

    document_ids: set[int] = set()
    revision_ids: set[int] = set()
    source_paths: set[str] = set()
    chunk_ids: set[str] = set()
    chunk_indices: set[int] = set()
    for chunk in records:
        if not isinstance(chunk, DocumentChunk):
            raise ValueError("each chunk must be a DocumentChunk")
        for field, value in (
            ("document_id", chunk.document_id),
            ("revision_id", chunk.revision_id),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        document_ids.add(chunk.document_id)
        revision_ids.add(chunk.revision_id)
        if not isinstance(chunk.source_path, str) or not chunk.source_path.strip():
            raise ValueError("source_path must be non-empty text")
        source_paths.add(chunk.source_path)
        if (
            isinstance(chunk.chunk_index, bool)
            or not isinstance(chunk.chunk_index, int)
            or chunk.chunk_index < 0
        ):
            raise ValueError("chunk_index must be a non-negative integer")
        if not isinstance(chunk.chunk_id, str) or not _SHA256.fullmatch(chunk.chunk_id):
            raise ValueError("chunk_id must be a lowercase SHA-256 digest")
        if not isinstance(chunk.text, str) or not chunk.text.strip():
            raise ValueError("chunk text must be non-empty")
        if (
            isinstance(chunk.character_count, bool)
            or not isinstance(chunk.character_count, int)
            or chunk.character_count != len(chunk.text)
            or chunk.character_count < 1
        ):
            raise ValueError("character_count must match the chunk text")
        if (
            isinstance(chunk.token_count, bool)
            or not isinstance(chunk.token_count, int)
            or chunk.token_count < 1
        ):
            raise ValueError("token_count must be a positive integer")
        if chunk.heading_breadcrumb is not None and not isinstance(
            chunk.heading_breadcrumb, str
        ):
            raise ValueError("heading_breadcrumb must be text or None")
        if chunk.chunk_id != _chunk_digest(
            chunk.document_id,
            chunk.revision_id,
            chunk.chunk_index,
            chunk.heading_breadcrumb,
            chunk.text,
        ):
            raise EmbeddingConflictError(
                "chunk identity conflicts with its provenance or content"
            )
        if chunk.chunk_id in chunk_ids:
            raise EmbeddingConflictError("embedding batch contains duplicate chunk IDs")
        if chunk.chunk_index in chunk_indices:
            raise EmbeddingConflictError(
                "embedding batch contains duplicate chunk indices"
            )
        chunk_ids.add(chunk.chunk_id)
        chunk_indices.add(chunk.chunk_index)

    if (
        len(document_ids) != 1
        or len(revision_ids) != 1
        or len(source_paths) != 1
    ):
        raise ValueError("an embedding batch must belong to one source revision")
    return records


def _serialize_vectors(
    vectors: Sequence[Sequence[float]],
    expected_count: int,
    dimension: int,
) -> tuple[tuple[bytes, str], ...]:
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = np.asarray(vectors, dtype=np.dtype("<f4"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("vectors must be a rectangular numeric matrix") from exc

    expected_shape = (expected_count, dimension)
    if matrix.shape != expected_shape:
        raise ValueError(f"vectors must have shape {expected_shape}, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("vectors must contain only finite values")

    matrix = np.ascontiguousarray(matrix, dtype=np.dtype("<f4"))
    serialized: list[tuple[bytes, str]] = []
    for vector in matrix:
        data = vector.tobytes(order="C")
        if len(data) != dimension * 4:
            raise ValueError("serialized vector length does not match its dimension")
        serialized.append((data, hashlib.sha256(data).hexdigest()))
    return tuple(serialized)


def _is_unique_conflict(error: IntegrityError) -> bool:
    original = error.orig
    constraint_name = getattr(
        getattr(original, "diag", None),
        "constraint_name",
        None,
    )
    if constraint_name in _UNIQUE_CONSTRAINTS:
        return True

    message = str(original).lower()
    return any(
        fragment in message
        for fragment in (
            "unique constraint failed: embedding_models.model_name",
            "unique constraint failed: knowledge_chunks.chunk_id",
            "unique constraint failed: knowledge_chunks.revision_id",
            "unique constraint failed: chunk_embeddings.chunk_record_id",
        )
    )


def _same_chunk(record: KnowledgeChunkRecord, chunk: DocumentChunk) -> bool:
    return (
        record.revision_id == chunk.revision_id
        and record.chunk_id == chunk.chunk_id
        and record.chunk_index == chunk.chunk_index
        and record.heading_breadcrumb == chunk.heading_breadcrumb
        and record.text == chunk.text
        and record.character_count == chunk.character_count
        and record.token_count == chunk.token_count
    )


def persist_chunk_embeddings(
    session: Session,
    model: EmbeddingModelInput,
    chunks: Sequence[DocumentChunk],
    vectors: Sequence[Sequence[float]],
) -> EmbeddingPersistenceSummary:
    config_json = _validate_model(model)
    records = _validate_chunks(chunks)
    serialized_vectors = _serialize_vectors(
        vectors,
        len(records),
        model.embedding_dimension,
    )
    document_id = records[0].document_id
    revision_id = records[0].revision_id

    try:
        with session.begin():
            dialect = session.get_bind().dialect.name
            if dialect == "sqlite":
                session.connection().exec_driver_sql("BEGIN IMMEDIATE")

            source_revision = session.scalar(
                select(KnowledgeDocumentRevisionRecord)
                .where(KnowledgeDocumentRevisionRecord.id == revision_id)
                .with_for_update()
            )
            if source_revision is None:
                raise LookupError(f"Unknown knowledge document revision: {revision_id}")
            if source_revision.document_id != document_id:
                raise EmbeddingConflictError(
                    "chunk document_id does not match its source revision"
                )
            source_document = session.get(KnowledgeDocumentRecord, document_id)
            if source_document is None:
                raise LookupError(f"Unknown knowledge document: {document_id}")
            if source_document.relative_path != records[0].source_path:
                raise EmbeddingConflictError(
                    "chunk source_path does not match its knowledge document"
                )

            model_record = session.scalar(
                select(EmbeddingModelRecord)
                .where(
                    EmbeddingModelRecord.model_name == model.model_name,
                    EmbeddingModelRecord.model_revision == model.model_revision,
                    EmbeddingModelRecord.fastembed_version
                    == model.fastembed_version,
                    EmbeddingModelRecord.model_manifest_sha256
                    == model.model_manifest_sha256,
                    EmbeddingModelRecord.tokenizer_manifest_sha256
                    == model.tokenizer_manifest_sha256,
                )
                .with_for_update()
            )
            if model_record is None:
                model_record = EmbeddingModelRecord(
                    model_name=model.model_name,
                    model_revision=model.model_revision,
                    fastembed_version=model.fastembed_version,
                    model_manifest_sha256=model.model_manifest_sha256,
                    tokenizer_manifest_sha256=model.tokenizer_manifest_sha256,
                    embedding_dimension=model.embedding_dimension,
                    vector_format=model.vector_format,
                    config_json=config_json,
                )
                session.add(model_record)
                session.flush()
            elif (
                model_record.embedding_dimension != model.embedding_dimension
                or model_record.vector_format != model.vector_format
                or model_record.config_json != config_json
            ):
                raise EmbeddingConflictError(
                    "model identity already exists with different dimension or config"
                )

            chunk_ids = [chunk.chunk_id for chunk in records]
            chunk_indices = [chunk.chunk_index for chunk in records]
            existing_by_id = {
                record.chunk_id: record
                for record in session.scalars(
                    select(KnowledgeChunkRecord)
                    .where(KnowledgeChunkRecord.chunk_id.in_(chunk_ids))
                    .with_for_update()
                )
            }
            existing_by_index = {
                record.chunk_index: record
                for record in session.scalars(
                    select(KnowledgeChunkRecord)
                    .where(
                        KnowledgeChunkRecord.revision_id == revision_id,
                        KnowledgeChunkRecord.chunk_index.in_(chunk_indices),
                    )
                    .with_for_update()
                )
            }

            resolved_chunks: list[KnowledgeChunkRecord] = []
            new_chunks: list[KnowledgeChunkRecord] = []
            existing_chunk_count = 0
            for chunk in records:
                by_id = existing_by_id.get(chunk.chunk_id)
                by_index = existing_by_index.get(chunk.chunk_index)
                if by_id is not None:
                    if not _same_chunk(by_id, chunk):
                        raise EmbeddingConflictError(
                            "chunk identity already exists with different content or provenance"
                        )
                    if by_index is not None and by_index.id != by_id.id:
                        raise EmbeddingConflictError(
                            "source revision chunk index already belongs to another chunk"
                        )
                    resolved_chunks.append(by_id)
                    existing_chunk_count += 1
                elif by_index is not None:
                    raise EmbeddingConflictError(
                        "source revision chunk index already belongs to another chunk"
                    )
                else:
                    chunk_record = KnowledgeChunkRecord(
                        revision_id=chunk.revision_id,
                        chunk_id=chunk.chunk_id,
                        chunk_index=chunk.chunk_index,
                        heading_breadcrumb=chunk.heading_breadcrumb,
                        text=chunk.text,
                        character_count=chunk.character_count,
                        token_count=chunk.token_count,
                    )
                    new_chunks.append(chunk_record)
                    resolved_chunks.append(chunk_record)

            session.add_all(new_chunks)
            session.flush()

            chunk_record_ids = [chunk.id for chunk in resolved_chunks]
            existing_embeddings = {
                record.chunk_record_id: record
                for record in session.scalars(
                    select(ChunkEmbeddingRecord)
                    .where(
                        ChunkEmbeddingRecord.chunk_record_id.in_(chunk_record_ids),
                        ChunkEmbeddingRecord.model_id == model_record.id,
                    )
                    .with_for_update()
                )
            }
            new_embeddings: list[ChunkEmbeddingRecord] = []
            existing_embedding_count = 0
            for chunk_record, (vector_data, vector_sha256) in zip(
                resolved_chunks,
                serialized_vectors,
                strict=True,
            ):
                stored = existing_embeddings.get(chunk_record.id)
                if stored is not None:
                    stored_digest_is_valid = (
                        isinstance(stored.vector_sha256, str)
                        and _SHA256.fullmatch(stored.vector_sha256) is not None
                        and hashlib.sha256(stored.vector_data).hexdigest()
                        == stored.vector_sha256
                    )
                    if (
                        not stored_digest_is_valid
                        or stored.dimension != model.embedding_dimension
                        or stored.vector_sha256 != vector_sha256
                        or stored.vector_data != vector_data
                    ):
                        raise EmbeddingConflictError(
                            "chunk/model pair already exists with a different vector"
                        )
                    existing_embedding_count += 1
                else:
                    new_embeddings.append(
                        ChunkEmbeddingRecord(
                            chunk_record_id=chunk_record.id,
                            model_id=model_record.id,
                            dimension=model.embedding_dimension,
                            vector_data=vector_data,
                            vector_sha256=vector_sha256,
                        )
                    )

            session.add_all(new_embeddings)
            session.flush()
            result = EmbeddingPersistenceSummary(
                model_id=model_record.id,
                inserted_chunks=len(new_chunks),
                existing_chunks=existing_chunk_count,
                inserted_embeddings=len(new_embeddings),
                existing_embeddings=existing_embedding_count,
            )
        return result
    except IntegrityError as exc:
        if _is_unique_conflict(exc):
            raise ConcurrentEmbeddingWriteError(
                "A concurrent embedding write changed the same identity; retry"
            ) from exc
        raise
    except OperationalError as exc:
        if dialect == "sqlite" and "locked" in str(exc.orig).lower():
            raise ConcurrentEmbeddingWriteError(
                "The SQLite database is busy; retry the embedding write"
            ) from exc
        raise


def load_embeddings_for_model(
    session: Session,
    *,
    model_id: int,
) -> tuple[StoredChunkEmbedding, ...]:
    if isinstance(model_id, bool) or not isinstance(model_id, int) or model_id < 1:
        raise ValueError("model_id must be a positive integer")

    statement = (
        select(
            EmbeddingModelRecord,
            ChunkEmbeddingRecord,
            KnowledgeChunkRecord,
            KnowledgeDocumentRevisionRecord,
            KnowledgeDocumentRecord,
        )
        .select_from(EmbeddingModelRecord)
        .outerjoin(
            ChunkEmbeddingRecord,
            ChunkEmbeddingRecord.model_id == EmbeddingModelRecord.id,
        )
        .outerjoin(
            KnowledgeChunkRecord,
            KnowledgeChunkRecord.id == ChunkEmbeddingRecord.chunk_record_id,
        )
        .outerjoin(
            KnowledgeDocumentRevisionRecord,
            KnowledgeDocumentRevisionRecord.id == KnowledgeChunkRecord.revision_id,
        )
        .outerjoin(
            KnowledgeDocumentRecord,
            KnowledgeDocumentRecord.id
            == KnowledgeDocumentRevisionRecord.document_id,
        )
        .where(EmbeddingModelRecord.id == model_id)
        .order_by(KnowledgeChunkRecord.chunk_id)
    )

    with session.begin():
        rows = session.execute(statement).all()
        if not rows:
            raise LookupError(f"Unknown embedding model: {model_id}")

        model_record = rows[0][0]
        if (
            isinstance(model_record.embedding_dimension, bool)
            or not isinstance(model_record.embedding_dimension, int)
            or model_record.embedding_dimension < 1
        ):
            raise StoredEmbeddingIntegrityError(
                f"Embedding model {model_id} has an invalid dimension"
            )
        if model_record.vector_format != _VECTOR_FORMAT:
            raise StoredEmbeddingIntegrityError(
                f"Embedding model {model_id} uses an unsupported vector format"
            )

        stored: list[StoredChunkEmbedding] = []
        for current_model, embedding, chunk, revision, document in rows:
            if current_model.id != model_record.id:
                raise StoredEmbeddingIntegrityError(
                    "Embedding query returned inconsistent model records"
                )
            if embedding is None:
                if any(value is not None for value in (chunk, revision, document)):
                    raise StoredEmbeddingIntegrityError(
                        f"Embedding model {model_id} has incomplete chunk provenance"
                    )
                continue
            if chunk is None or revision is None or document is None:
                raise StoredEmbeddingIntegrityError(
                    f"Embedding {embedding.id} has incomplete chunk provenance"
                )
            if (
                chunk.revision_id != revision.id
                or revision.document_id != document.id
                or not isinstance(document.relative_path, str)
                or not document.relative_path.strip()
            ):
                raise StoredEmbeddingIntegrityError(
                    f"Embedding {embedding.id} has inconsistent document provenance"
                )
            if (
                isinstance(embedding.dimension, bool)
                or not isinstance(embedding.dimension, int)
                or embedding.dimension != model_record.embedding_dimension
            ):
                raise StoredEmbeddingIntegrityError(
                    f"Embedding {embedding.id} dimension does not match model {model_id}"
                )

            vector_data = embedding.vector_data
            if not isinstance(vector_data, (bytes, bytearray, memoryview)):
                raise StoredEmbeddingIntegrityError(
                    f"Embedding {embedding.id} vector data is not binary"
                )
            vector_bytes = bytes(vector_data)
            expected_byte_length = model_record.embedding_dimension * 4
            if len(vector_bytes) != expected_byte_length:
                raise StoredEmbeddingIntegrityError(
                    f"Embedding {embedding.id} has {len(vector_bytes)} vector bytes; "
                    f"expected {expected_byte_length}"
                )
            if (
                not isinstance(embedding.vector_sha256, str)
                or not _SHA256.fullmatch(embedding.vector_sha256)
                or hashlib.sha256(vector_bytes).hexdigest()
                != embedding.vector_sha256
            ):
                raise StoredEmbeddingIntegrityError(
                    f"Embedding {embedding.id} vector SHA-256 digest is invalid"
                )

            vector = np.frombuffer(vector_bytes, dtype=np.dtype("<f4")).copy()
            if not np.isfinite(vector).all():
                raise StoredEmbeddingIntegrityError(
                    f"Embedding {embedding.id} contains non-finite vector values"
                )
            if (
                not isinstance(chunk.text, str)
                or not chunk.text.strip()
                or chunk.character_count != len(chunk.text)
                or isinstance(chunk.chunk_index, bool)
                or not isinstance(chunk.chunk_index, int)
                or chunk.chunk_index < 0
                or (
                    chunk.heading_breadcrumb is not None
                    and not isinstance(chunk.heading_breadcrumb, str)
                )
                or not isinstance(chunk.token_count, int)
                or isinstance(chunk.token_count, bool)
                or chunk.token_count < 1
            ):
                raise StoredEmbeddingIntegrityError(
                    f"Chunk {chunk.chunk_id} has inconsistent text metadata"
                )
            if (
                not isinstance(chunk.chunk_id, str)
                or not _SHA256.fullmatch(chunk.chunk_id)
                or chunk.chunk_id
                != _chunk_digest(
                    document.id,
                    revision.id,
                    chunk.chunk_index,
                    chunk.heading_breadcrumb,
                    chunk.text,
                )
            ):
                raise StoredEmbeddingIntegrityError(
                    f"Chunk {chunk.chunk_id} identity conflicts with its provenance "
                    "or content"
                )
            stored.append(
                StoredChunkEmbedding(
                    model_id=model_record.id,
                    chunk_id=chunk.chunk_id,
                    document_id=document.id,
                    revision_id=revision.id,
                    source_path=document.relative_path,
                    heading_breadcrumb=chunk.heading_breadcrumb,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    character_count=chunk.character_count,
                    token_count=chunk.token_count,
                    vector=vector,
                )
            )
        return tuple(stored)
