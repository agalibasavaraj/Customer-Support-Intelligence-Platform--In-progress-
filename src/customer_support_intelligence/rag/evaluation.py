"""In-memory retrieval evaluation for explicitly fictional test content."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from customer_support_intelligence.db.embedding_repositories import (
    StoredChunkEmbedding,
)
from customer_support_intelligence.rag.similarity import rank_similar_chunks

SYNTHETIC_NOTICE = (
    "FICTIONAL TEST CONTENT — NON-AUTHORITATIVE; NOT REAL BANKING GUIDANCE."
)
_SYNTHETIC_MODEL_ID = 1


class TextEmbedder(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> ArrayLike: ...


@dataclass(frozen=True)
class SyntheticEvaluationDocument:
    chunk_id: str
    text: str


@dataclass(frozen=True)
class SyntheticEvaluationQuery:
    query_id: str
    text: str
    relevant_chunk_ids: tuple[str, ...]
    judgments_exhaustive: bool


@dataclass(frozen=True)
class QueryRetrievalEvaluation:
    query_id: str
    answerable: bool
    retrieved_chunk_ids: tuple[str, ...]
    precision_at_k: float | None
    recall_at_k: float | None
    reciprocal_rank_at_k: float | None
    top_similarity: float | None


@dataclass(frozen=True)
class RetrievalEvaluationReport:
    top_k: int
    embedding_model: str
    embedding_revision: str
    embedding_library_version: str
    corpus_sha256: str
    judgments_sha256: str
    query_count: int
    answerable_query_count: int
    unanswerable_query_count: int
    mean_precision_at_k: float | None
    mean_recall_at_k: float | None
    mean_reciprocal_rank_at_k: float | None
    unanswerable_queries_with_results: int
    unanswerable_mean_top_similarity: float | None
    per_query: tuple[QueryRetrievalEvaluation, ...]


def _require_non_empty_text(value: str, *, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


def _sha256_json(value: object) -> str:
    serialized = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _validate_embedding_matrix(
    values: ArrayLike,
    *,
    expected_rows: int,
) -> NDArray[np.float32]:
    try:
        vectors = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("embedder must return a numeric matrix") from exc
    if vectors.ndim != 2 or vectors.shape[0] != expected_rows:
        raise ValueError("embedder must return one vector per input text")
    if vectors.dtype.kind not in "iuf":
        raise ValueError("embedder must return a numeric matrix")
    if vectors.shape[1] == 0:
        raise ValueError("embedder must return finite, non-empty vectors")
    try:
        vectors = vectors.astype(np.float32, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("embedder must return a numeric matrix") from exc
    if not np.isfinite(vectors).all():
        raise ValueError("embedder must return finite, non-empty vectors")
    return vectors


def evaluate_in_memory(
    documents: Sequence[SyntheticEvaluationDocument],
    queries: Sequence[SyntheticEvaluationQuery],
    *,
    embedder: TextEmbedder,
    embedding_model: str,
    embedding_revision: str,
    embedding_library_version: str,
    top_k: int = 5,
) -> RetrievalEvaluationReport:
    """Embed fictional documents and queries in memory, then score retrieval.

    The embedder is injected; this function never loads a model, accesses a
    database, or persists vectors. Zero vectors are permitted and receive a
    similarity of 0.0, matching the shared ranker's contract. Empty relevance
    sets mean the judgments exhaustively found no relevant chunk. Metrics are
    macro-averaged over answerable queries only. Precision@K divides by K;
    Recall@K divides by the total judged relevant chunks; reciprocal rank is
    zero when no relevant chunk appears in the first K results.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    _require_non_empty_text(embedding_model, name="embedding_model")
    _require_non_empty_text(embedding_revision, name="embedding_revision")
    _require_non_empty_text(
        embedding_library_version,
        name="embedding_library_version",
    )
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise ValueError("documents must be a sequence")
    if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence):
        raise ValueError("queries must be a sequence")
    if not queries:
        raise ValueError("queries must not be empty")

    document_ids: set[str] = set()
    for document in documents:
        if not isinstance(document, SyntheticEvaluationDocument):
            raise ValueError("each document must be synthetic evaluation content")
        _require_non_empty_text(document.chunk_id, name="chunk_id")
        _require_non_empty_text(document.text, name="document text")
        if document.chunk_id in document_ids:
            raise ValueError("document chunk_ids must be unique")
        document_ids.add(document.chunk_id)

    query_ids: set[str] = set()
    for query in queries:
        if not isinstance(query, SyntheticEvaluationQuery):
            raise ValueError("each query must be a synthetic evaluation query")
        _require_non_empty_text(query.query_id, name="query_id")
        _require_non_empty_text(query.text, name="query text")
        if query.query_id in query_ids:
            raise ValueError("query_ids must be unique")
        query_ids.add(query.query_id)
        if query.judgments_exhaustive is not True:
            raise ValueError("each query must have exhaustive relevance judgments")
        if isinstance(query.relevant_chunk_ids, (str, bytes)) or not isinstance(
            query.relevant_chunk_ids, Sequence
        ):
            raise ValueError("relevant_chunk_ids must be a sequence")
        if any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in query.relevant_chunk_ids
        ):
            raise ValueError("relevant_chunk_ids must contain non-empty text IDs")
        if len(set(query.relevant_chunk_ids)) != len(query.relevant_chunk_ids):
            raise ValueError("relevant_chunk_ids must be unique")
        if not set(query.relevant_chunk_ids).issubset(document_ids):
            raise ValueError(
                f"query {query.query_id!r} refers to an unknown relevant chunk"
            )

    document_texts = [document.text for document in documents]
    query_texts = [query.text for query in queries]
    embedding_texts = document_texts + query_texts
    embedding_values = embedder.embed_texts(embedding_texts)
    vectors = _validate_embedding_matrix(
        embedding_values,
        expected_rows=len(embedding_texts),
    )

    candidates = tuple(
        StoredChunkEmbedding(
            model_id=_SYNTHETIC_MODEL_ID,
            chunk_id=document.chunk_id,
            document_id=index + 1,
            revision_id=1,
            source_path=f"synthetic://non-authoritative/{document.chunk_id}",
            heading_breadcrumb=None,
            chunk_index=index,
            text=f"{SYNTHETIC_NOTICE}\n{document_texts[index]}",
            character_count=len(
                f"{SYNTHETIC_NOTICE}\n{document_texts[index]}"
            ),
            token_count=0,
            vector=vectors[index].copy(),
        )
        for index, document in enumerate(documents)
    )
    query_vectors = vectors[len(documents) :]

    per_query: list[QueryRetrievalEvaluation] = []
    answerable_metrics: list[tuple[float, float, float]] = []
    unanswerable_scores: list[float] = []
    unanswerable_with_results = 0
    for query, query_vector in zip(queries, query_vectors, strict=True):
        ranked = rank_similar_chunks(query_vector, candidates, top_k=top_k)
        retrieved_ids = tuple(item.embedding.chunk_id for item in ranked)
        relevant_ids = set(query.relevant_chunk_ids)
        answerable = bool(relevant_ids)

        if answerable:
            hits = sum(chunk_id in relevant_ids for chunk_id in retrieved_ids)
            precision = hits / top_k if top_k else 0.0
            recall = hits / len(relevant_ids)
            reciprocal_rank = next(
                (
                    1.0 / rank
                    for rank, chunk_id in enumerate(retrieved_ids, start=1)
                    if chunk_id in relevant_ids
                ),
                0.0,
            )
            answerable_metrics.append((precision, recall, reciprocal_rank))
        else:
            precision = recall = reciprocal_rank = None
            if ranked:
                unanswerable_with_results += 1
                unanswerable_scores.append(ranked[0].similarity)

        per_query.append(
            QueryRetrievalEvaluation(
                query_id=query.query_id,
                answerable=answerable,
                retrieved_chunk_ids=retrieved_ids,
                precision_at_k=precision,
                recall_at_k=recall,
                reciprocal_rank_at_k=reciprocal_rank,
                top_similarity=ranked[0].similarity if ranked else None,
            )
        )

    document_fingerprint = _sha256_json(
        {
            "notice": SYNTHETIC_NOTICE,
            "documents": [
                {"chunk_id": document.chunk_id, "text": document.text}
                for document in documents
            ],
        }
    )
    judgments_fingerprint = _sha256_json(
        {
            "notice": SYNTHETIC_NOTICE,
            "queries": [
                {
                    "query_id": query.query_id,
                    "text": query.text,
                    "relevant_chunk_ids": sorted(query.relevant_chunk_ids),
                    "judgments_exhaustive": query.judgments_exhaustive,
                }
                for query in queries
            ],
        }
    )

    return RetrievalEvaluationReport(
        top_k=top_k,
        embedding_model=embedding_model,
        embedding_revision=embedding_revision,
        embedding_library_version=embedding_library_version,
        corpus_sha256=document_fingerprint,
        judgments_sha256=judgments_fingerprint,
        query_count=len(queries),
        answerable_query_count=len(answerable_metrics),
        unanswerable_query_count=len(queries) - len(answerable_metrics),
        mean_precision_at_k=(
            fmean(values[0] for values in answerable_metrics)
            if answerable_metrics
            else None
        ),
        mean_recall_at_k=(
            fmean(values[1] for values in answerable_metrics)
            if answerable_metrics
            else None
        ),
        mean_reciprocal_rank_at_k=(
            fmean(values[2] for values in answerable_metrics)
            if answerable_metrics
            else None
        ),
        unanswerable_queries_with_results=unanswerable_with_results,
        unanswerable_mean_top_similarity=(
            fmean(unanswerable_scores) if unanswerable_scores else None
        ),
        per_query=tuple(per_query),
    )
