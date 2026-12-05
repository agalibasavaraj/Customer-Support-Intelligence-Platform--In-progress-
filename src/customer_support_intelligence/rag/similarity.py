"""Cosine-similarity ranking for persisted chunk embeddings."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from customer_support_intelligence.db.embedding_repositories import (
    StoredChunkEmbedding,
)


@dataclass(frozen=True)
class RankedChunkEmbedding:
    embedding: StoredChunkEmbedding
    similarity: float


def _validated_vector(value: ArrayLike, *, name: str) -> NDArray[np.float64]:
    try:
        vector = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional numeric vector") from exc
    if vector.ndim != 1 or vector.size == 0 or vector.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a non-empty one-dimensional numeric vector")
    vector = vector.astype(np.float64, copy=False)
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _cosine_similarity(
    query: NDArray[np.float64],
    candidate: NDArray[np.float64],
) -> float:
    query_scale = float(np.max(np.abs(query)))
    candidate_scale = float(np.max(np.abs(candidate)))
    if query_scale == 0.0 or candidate_scale == 0.0:
        return 0.0

    normalized_query = query / query_scale
    normalized_candidate = candidate / candidate_scale
    normalized_query /= np.linalg.norm(normalized_query)
    normalized_candidate /= np.linalg.norm(normalized_candidate)
    score = float(np.dot(normalized_query, normalized_candidate))
    return float(np.clip(score, -1.0, 1.0))


def rank_similar_chunks(
    query_embedding: ArrayLike,
    candidates: Iterable[StoredChunkEmbedding],
    *,
    top_k: int = 5,
) -> tuple[RankedChunkEmbedding, ...]:
    """Rank model-filtered stored embeddings by cosine similarity.

    Zero-magnitude vectors receive a similarity of 0.0. Equal scores are
    ordered by chunk ID so results are stable regardless of database row order.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise ValueError("candidates must be an iterable of stored chunk embeddings")

    query = _validated_vector(query_embedding, name="query_embedding")
    ranked: list[RankedChunkEmbedding] = []
    model_id: int | None = None
    seen_chunk_ids: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, StoredChunkEmbedding):
            raise ValueError("each candidate must be a StoredChunkEmbedding")
        if not isinstance(candidate.chunk_id, str):
            raise ValueError("candidate chunk_id must be text")
        if candidate.chunk_id in seen_chunk_ids:
            raise ValueError("candidate chunk_ids must be unique")
        seen_chunk_ids.add(candidate.chunk_id)
        if model_id is None:
            model_id = candidate.model_id
        elif candidate.model_id != model_id:
            raise ValueError("candidates must belong to one embedding model")

        vector = _validated_vector(candidate.vector, name="candidate vector")
        if vector.size != query.size:
            raise ValueError(
                "query and candidate vectors must have the same dimension"
            )
        ranked.append(
            RankedChunkEmbedding(
                embedding=candidate,
                similarity=_cosine_similarity(query, vector),
            )
        )

    ranked.sort(key=lambda result: (-result.similarity, result.embedding.chunk_id))
    return tuple(ranked[:top_k])
