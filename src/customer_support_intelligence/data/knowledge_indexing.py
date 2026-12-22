from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from customer_support_intelligence.data.knowledge_ingestion import (
    KnowledgeDocumentError,
    ingest_knowledge_document,
)
from customer_support_intelligence.db.embedding_repositories import (
    EmbeddingPersistenceSummary,
)
from customer_support_intelligence.db.models import (
    ChunkEmbeddingRecord,
    EmbeddingModelRecord,
    KnowledgeChunkRecord,
)
from customer_support_intelligence.rag.chunking import (
    ChunkingConfig,
    DocumentChunk,
    chunk_document,
)
from customer_support_intelligence.rag.embeddings import FastEmbedTextEncoder


@dataclass(frozen=True)
class KnowledgeIndexResult:
    source_path: str
    revision: int
    document_status: str
    chunk_count: int
    inserted_chunks: int
    existing_chunks: int
    inserted_embeddings: int
    existing_embeddings: int


def _chunks_for_revision(
    document_id: int,
    revision_id: int,
    source_path: str,
    text: str,
    media_type: str,
    encoder: FastEmbedTextEncoder,
) -> tuple[DocumentChunk, ...]:
    return chunk_document(
        document_id=document_id,
        revision_id=revision_id,
        source_path=source_path,
        text=text,
        media_type=media_type,
        config=ChunkingConfig(max_tokens=450, overlap_tokens=40),
        tokenizer=encoder.tokenizer,
    )


def index_knowledge_document(
    session_factory: sessionmaker[Session],
    knowledge_root: Path,
    source_path: str,
    encoder: FastEmbedTextEncoder,
) -> KnowledgeIndexResult:
    with session_factory() as session:
        ingestion = ingest_knowledge_document(
            session,
            knowledge_root,
            source_path,
        )

    with session_factory() as session:
        from customer_support_intelligence.db.models import (
            KnowledgeDocumentRevisionRecord,
        )

        revision = session.get(
            KnowledgeDocumentRevisionRecord,
            ingestion.revision_id,
        )
        if revision is None:
            raise LookupError(
                f"Knowledge revision disappeared during indexing: {ingestion.revision_id}"
            )
        chunks = _chunks_for_revision(
            ingestion.document_id,
            ingestion.revision_id,
            ingestion.relative_path,
            revision.normalized_text,
            revision.media_type,
            encoder,
        )

    if not chunks:
        raise KnowledgeDocumentError(
            f"Document contains no indexable paragraphs: {source_path}"
        )

    model = encoder.persistence_model
    with session_factory() as session:
        model_id = session.scalar(
            select(EmbeddingModelRecord.id).where(
                EmbeddingModelRecord.model_name == model.model_name,
                EmbeddingModelRecord.model_revision == model.model_revision,
                EmbeddingModelRecord.fastembed_version == model.fastembed_version,
                EmbeddingModelRecord.model_manifest_sha256
                == model.model_manifest_sha256,
                EmbeddingModelRecord.tokenizer_manifest_sha256
                == model.tokenizer_manifest_sha256,
            )
        )
        embedding_count = 0
        if model_id is not None:
            embedding_count = session.scalar(
                select(func.count(ChunkEmbeddingRecord.id))
                .join(
                    KnowledgeChunkRecord,
                    KnowledgeChunkRecord.id == ChunkEmbeddingRecord.chunk_record_id,
                )
                .where(
                    KnowledgeChunkRecord.revision_id == ingestion.revision_id,
                    ChunkEmbeddingRecord.model_id == model_id,
                )
            ) or 0
        if ingestion.status == "unchanged" and embedding_count == len(chunks):
            return KnowledgeIndexResult(
                source_path=ingestion.relative_path,
                revision=ingestion.revision,
                document_status="unchanged",
                chunk_count=len(chunks),
                inserted_chunks=0,
                existing_chunks=len(chunks),
                inserted_embeddings=0,
                existing_embeddings=len(chunks),
            )

    with session_factory() as session:
        persistence: EmbeddingPersistenceSummary = encoder.persist_chunks(
            session,
            chunks,
        )

    return KnowledgeIndexResult(
        source_path=ingestion.relative_path,
        revision=ingestion.revision,
        document_status=ingestion.status,
        chunk_count=len(chunks),
        inserted_chunks=persistence.inserted_chunks,
        existing_chunks=persistence.existing_chunks,
        inserted_embeddings=persistence.inserted_embeddings,
        existing_embeddings=persistence.existing_embeddings,
    )


def _knowledge_paths(root: Path) -> tuple[str, ...]:
    resolved_root = root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise KnowledgeDocumentError("Knowledge root is not a directory")

    discovered: list[str] = []

    def visit(directory: Path) -> None:
        with os.scandir(directory) as entries:
            for entry in sorted(entries, key=lambda item: item.name.casefold()):
                path = Path(entry.path)
                metadata = os.lstat(path)
                is_reparse = bool(getattr(metadata, "st_file_attributes", 0) & 0x400)
                if is_reparse or entry.is_symlink():
                    raise KnowledgeDocumentError(
                        f"Knowledge root contains a symbolic link or reparse point: "
                        f"{path.relative_to(resolved_root).as_posix()}"
                    )
                if entry.is_dir(follow_symlinks=False):
                    visit(path)
                elif entry.is_file(follow_symlinks=False) and path.suffix.casefold() in {
                    ".md",
                    ".txt",
                }:
                    discovered.append(
                        path.relative_to(resolved_root).as_posix()
                    )

    visit(resolved_root)
    return tuple(discovered)


def index_knowledge_base(
    session_factory: sessionmaker[Session],
    knowledge_root: Path,
    encoder: FastEmbedTextEncoder,
) -> tuple[KnowledgeIndexResult, ...]:
    paths = _knowledge_paths(knowledge_root)
    if not paths:
        raise KnowledgeDocumentError(
            f"No Markdown or text documents found under {knowledge_root}"
        )
    return tuple(
        index_knowledge_document(
            session_factory,
            knowledge_root,
            source_path,
            encoder,
        )
        for source_path in paths
    )
