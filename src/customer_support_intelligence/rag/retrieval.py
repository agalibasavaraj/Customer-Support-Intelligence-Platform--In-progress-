"""Database-backed similarity retrieval for stored chunk embeddings."""

from __future__ import annotations

from numpy.typing import ArrayLike
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from customer_support_intelligence.db.embedding_repositories import (
    load_embeddings_for_model,
)
from customer_support_intelligence.db.models import KnowledgeDocumentRevisionRecord
from customer_support_intelligence.rag.similarity import (
    RankedChunkEmbedding,
    rank_similar_chunks,
)


def retrieve_similar_chunks(
    session: Session,
    *,
    model_id: int,
    query_embedding: ArrayLike,
    top_k: int = 5,
    latest_revision_only: bool = False,
) -> tuple[RankedChunkEmbedding, ...]:
    """Load one model's stored embeddings and rank them against a query vector.

    The session must be fresh and idle because the embedding repository owns
    the read transaction. Query vectors must already be available; this
    function does not generate them. When requested, only the latest document
    revision is eligible, even if it has not yet been embedded.
    """
    candidates = load_embeddings_for_model(session, model_id=model_id)
    if latest_revision_only:
        latest = (
            select(
                KnowledgeDocumentRevisionRecord.document_id,
                func.max(KnowledgeDocumentRevisionRecord.revision).label("revision"),
            )
            .group_by(KnowledgeDocumentRevisionRecord.document_id)
            .subquery()
        )
        statement = select(KnowledgeDocumentRevisionRecord.id).join(
            latest,
            (KnowledgeDocumentRevisionRecord.document_id == latest.c.document_id)
            & (KnowledgeDocumentRevisionRecord.revision == latest.c.revision),
        )
        with session.begin():
            latest_ids = set(session.scalars(statement))
        candidates = tuple(
            candidate for candidate in candidates if candidate.revision_id in latest_ids
        )
    return rank_similar_chunks(
        query_embedding,
        candidates,
        top_k=top_k,
    )
