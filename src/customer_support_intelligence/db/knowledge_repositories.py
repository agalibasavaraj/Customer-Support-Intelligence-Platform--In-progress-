from __future__ import annotations

import hmac
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from customer_support_intelligence.db.models import (
    KnowledgeDocumentRecord,
    KnowledgeDocumentRevisionRecord,
)


@dataclass(frozen=True)
class KnowledgeDocumentInput:
    source_key: str
    relative_path: str
    sha256: str
    byte_size: int
    media_type: str
    encoding: str
    normalization_version: str
    normalized_text: str


@dataclass(frozen=True)
class KnowledgeIngestionSummary:
    document_id: int
    revision_id: int
    revision: int
    source_key: str
    relative_path: str
    sha256: str
    byte_size: int
    status: str


class ConcurrentDocumentRevisionError(RuntimeError):
    pass


def _is_document_uniqueness_conflict(error: IntegrityError) -> bool:
    original = error.orig
    constraint_name = getattr(getattr(original, "diag", None), "constraint_name", None)
    if constraint_name in {
        "uq_knowledge_document_source_key",
        "uq_knowledge_document_revision",
    }:
        return True

    message = str(original).lower()
    return (
        "unique constraint failed: knowledge_documents.source_key" in message
        or (
            "unique constraint failed: knowledge_document_revisions.document_id"
            in message
            and "knowledge_document_revisions.revision" in message
        )
    )


def persist_knowledge_document(
    session: Session,
    document: KnowledgeDocumentInput,
    verify_source_stable: Callable[[], None],
) -> KnowledgeIngestionSummary:
    try:
        with session.begin():
            if session.get_bind().dialect.name == "sqlite":
                session.connection().exec_driver_sql("BEGIN IMMEDIATE")

            source = session.scalar(
                select(KnowledgeDocumentRecord)
                .where(KnowledgeDocumentRecord.source_key == document.source_key)
                .with_for_update()
            )
            if source is None:
                source = KnowledgeDocumentRecord(
                    source_key=document.source_key,
                    relative_path=document.relative_path,
                )
                session.add(source)
                session.flush()

            latest = session.scalar(
                select(KnowledgeDocumentRevisionRecord)
                .where(
                    KnowledgeDocumentRevisionRecord.document_id == source.id,
                )
                .order_by(KnowledgeDocumentRevisionRecord.revision.desc())
                .limit(1)
            )
            if latest is not None and hmac.compare_digest(
                latest.sha256, document.sha256
            ):
                verify_source_stable()
                return KnowledgeIngestionSummary(
                    document_id=source.id,
                    revision_id=latest.id,
                    revision=latest.revision,
                    source_key=source.source_key,
                    relative_path=source.relative_path,
                    sha256=latest.sha256,
                    byte_size=latest.byte_size,
                    status="unchanged",
                )

            revision_number = 1 if latest is None else latest.revision + 1
            revision = KnowledgeDocumentRevisionRecord(
                document_id=source.id,
                revision=revision_number,
                sha256=document.sha256,
                byte_size=document.byte_size,
                media_type=document.media_type,
                encoding=document.encoding,
                normalization_version=document.normalization_version,
                normalized_text=document.normalized_text,
            )
            session.add(revision)
            session.flush()
            verify_source_stable()
            return KnowledgeIngestionSummary(
                document_id=source.id,
                revision_id=revision.id,
                revision=revision_number,
                source_key=source.source_key,
                relative_path=source.relative_path,
                sha256=revision.sha256,
                byte_size=revision.byte_size,
                status="ingested",
            )
    except IntegrityError as exc:
        if _is_document_uniqueness_conflict(exc):
            raise ConcurrentDocumentRevisionError(
                "Another ingestion updated this document; retry the command"
            ) from exc
        raise
    except OperationalError as exc:
        if (
            session.get_bind().dialect.name == "sqlite"
            and "locked" in str(exc.orig).lower()
        ):
            raise ConcurrentDocumentRevisionError(
                "The SQLite database is busy; retry the command"
            ) from exc
        raise
