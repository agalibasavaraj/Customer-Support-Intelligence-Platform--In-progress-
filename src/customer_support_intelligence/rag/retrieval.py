"""Database-backed similarity retrieval for stored chunk embeddings."""

from __future__ import annotations

from numpy.typing import ArrayLike
from sqlalchemy.orm import Session

from customer_support_intelligence.db.embedding_repositories import (
    load_embeddings_for_model,
)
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
) -> tuple[RankedChunkEmbedding, ...]:
    """Load one model's stored embeddings and rank them against a query vector.

    The session must be fresh and idle because the embedding repository owns
    the read transaction. Query vectors must already be available; this
    function does not generate them.
    """
    candidates = load_embeddings_for_model(session, model_id=model_id)
    return rank_similar_chunks(
        query_embedding,
        candidates,
        top_k=top_k,
    )
