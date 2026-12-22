from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Callable

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from customer_support_intelligence.config import Settings
from customer_support_intelligence.db.embedding_repositories import (
    StoredChunkEmbedding,
)
from customer_support_intelligence.db.models import EmbeddingModelRecord
from customer_support_intelligence.ml.predict import (
    LoadedModel,
    load_model,
    predict_intent_with_confidence,
)
from customer_support_intelligence.rag.chunking import _chunk_digest
from customer_support_intelligence.rag.demo_knowledge import DEMO_KNOWLEDGE
from customer_support_intelligence.rag.embeddings import (
    BGE_EMBEDDING_DIMENSION,
    BGE_MODEL_NAME,
    FastEmbedTextEncoder,
    load_bge_encoder,
)
from customer_support_intelligence.rag.generation import (
    GeminiGenerationError,
    GeminiResponseGenerator,
    GroundingSource,
)
from customer_support_intelligence.rag.retrieval import retrieve_similar_chunks
from customer_support_intelligence.rag.similarity import RankedChunkEmbedding


@dataclass(frozen=True)
class SupportSource:
    chunk_id: str
    source_path: str
    heading: str | None
    excerpt: str
    text: str | None
    similarity: float


@dataclass(frozen=True)
class SupportAnalysis:
    intent: str
    classification_confidence: float
    answer: str
    answer_confidence: float
    abstained: bool
    sources: tuple[SupportSource, ...]
    retrieval_mode: str
    generation_mode: str
    citations: tuple[str, ...]


class SupportAnalysisError(RuntimeError):
    def __init__(self, message: str, *, code: str = "analysis_unavailable"):
        super().__init__(message)
        self.code = code


class SupportIntelligenceService:
    def __init__(
        self,
        settings: Settings,
        *,
        model_loader: Callable[[str, Path], LoadedModel] = load_model,
        encoder_loader: Callable[..., FastEmbedTextEncoder] = load_bge_encoder,
        answer_generator: GeminiResponseGenerator | None = None,
    ) -> None:
        self.settings = settings
        self._model_loader = model_loader
        self._encoder_loader = encoder_loader
        self._answer_generator = answer_generator or GeminiResponseGenerator(settings)
        self._model: LoadedModel | None = None
        self._encoder: FastEmbedTextEncoder | None = None
        self._demo_embeddings: tuple[StoredChunkEmbedding, ...] | None = None
        self._lock = RLock()

    @property
    def model(self) -> LoadedModel:
        with self._lock:
            if self._model is None:
                try:
                    self._model = self._model_loader(
                        self.settings.model_version,
                        self.settings.model_dir,
                    )
                except (OSError, ValueError) as exc:
                    raise SupportAnalysisError(
                        "The classification model is unavailable or invalid"
                    ) from exc
            return self._model

    @property
    def encoder(self) -> FastEmbedTextEncoder:
        with self._lock:
            if self._encoder is None:
                try:
                    self._encoder = self._encoder_loader(
                        allow_download=self.settings.allow_embedding_download,
                        cache_dir=self.settings.fastembed_cache_dir,
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    raise SupportAnalysisError(
                        "The semantic embedding model is unavailable in the local cache"
                    ) from exc
            return self._encoder

    def analyze(
        self,
        query: str,
        session_factory: sessionmaker[Session],
        *,
        top_k: int | None = None,
    ) -> SupportAnalysis:
        normalized_query = self._validate_query(query)
        prediction = predict_intent_with_confidence(
            self.model.pipeline,
            normalized_query,
        )
        selected_top_k = self.settings.retrieval_top_k if top_k is None else top_k
        if (
            isinstance(selected_top_k, bool)
            or not isinstance(selected_top_k, int)
            or not 1 <= selected_top_k <= 10
        ):
            raise ValueError("top_k must be between 1 and 10")

        ranked, retrieval_mode = self._retrieve(
            normalized_query,
            session_factory,
            selected_top_k,
        )
        relevant = tuple(
            result
            for result in ranked
            if result.similarity >= self.settings.retrieval_min_similarity
        )
        sources = tuple(self._source(result) for result in relevant)
        abstained = not sources
        generation_mode = "abstained"
        citations: tuple[str, ...] = ()
        if abstained:
            answer = (
                "I could not find sufficiently relevant indexed knowledge to support "
                "an answer. Please route this ticket to a human support agent."
            )
        else:
            try:
                generated = self._answer_generator.generate(
                    query=normalized_query,
                    intent=prediction.intent,
                    sources=tuple(
                        GroundingSource(
                            chunk_id=source.chunk_id,
                            source_path=source.source_path,
                            heading=source.heading,
                            text=source.text or source.excerpt,
                            similarity=source.similarity,
                        )
                        for source in sources
                    ),
                )
            except GeminiGenerationError as exc:
                raise SupportAnalysisError(str(exc), code=exc.code) from exc
            if generated.abstained:
                abstained = True
                answer = (
                    "The retrieved sources do not support a safe response. "
                    "Please route this ticket to a human support agent."
                )
                generation_mode = "gemini-abstained"
            else:
                answer = generated.answer
                citations = generated.cited_source_ids
                generation_mode = "gemini"
        answer_confidence = (
            0.0
            if abstained
            else self._answer_confidence(sources[0].similarity)
        )
        return SupportAnalysis(
            intent=prediction.intent,
            classification_confidence=prediction.confidence,
            answer=answer,
            answer_confidence=answer_confidence,
            abstained=abstained,
            sources=sources,
            retrieval_mode=retrieval_mode,
            generation_mode=generation_mode,
            citations=citations,
        )

    def _retrieve(
        self,
        query: str,
        session_factory: sessionmaker[Session],
        top_k: int,
    ) -> tuple[tuple[RankedChunkEmbedding, ...], str]:
        query_vector = self.encoder.embed_texts([query])[0]
        model_id = self._persisted_model_id(session_factory)
        if model_id is not None:
            with session_factory() as session:
                persisted = retrieve_similar_chunks(
                    session,
                    model_id=model_id,
                    query_embedding=query_vector,
                    top_k=top_k,
                    latest_revision_only=True,
                )
            if persisted:
                return persisted, "persisted-semantic"

        if not self.settings.demo_fallback_enabled:
            return (), "persisted-semantic"

        from customer_support_intelligence.rag.similarity import rank_similar_chunks

        demo_ranked = rank_similar_chunks(
            query_vector,
            self._get_demo_embeddings(),
            top_k=top_k,
        )
        return demo_ranked, "demo-semantic"

    def _persisted_model_id(
        self,
        session_factory: sessionmaker[Session],
    ) -> int | None:
        statement = (
            select(EmbeddingModelRecord.id)
            .where(
                EmbeddingModelRecord.model_name == BGE_MODEL_NAME,
                EmbeddingModelRecord.model_revision
                == self.encoder.manifest.revision,
                EmbeddingModelRecord.embedding_dimension
                == BGE_EMBEDDING_DIMENSION,
            )
            .order_by(EmbeddingModelRecord.id.desc())
            .limit(1)
        )
        with session_factory() as session:
            return session.scalar(statement)

    def _get_demo_embeddings(self) -> tuple[StoredChunkEmbedding, ...]:
        with self._lock:
            if self._demo_embeddings is not None:
                return self._demo_embeddings
            encoder = self.encoder
            vectors = encoder.embed_texts(
                [document.text for document in DEMO_KNOWLEDGE]
            )
            stored: list[StoredChunkEmbedding] = []
            for document_id, (document, vector) in enumerate(
                zip(DEMO_KNOWLEDGE, vectors, strict=True),
                start=1,
            ):
                chunk_id = _chunk_digest(
                    document_id,
                    1,
                    0,
                    document.heading,
                    document.text,
                )
                encoding = encoder.tokenizer.encode(document.text)
                stored.append(
                    StoredChunkEmbedding(
                        model_id=0,
                        chunk_id=chunk_id,
                        document_id=document_id,
                        revision_id=1,
                        source_path=document.source_path,
                        heading_breadcrumb=document.heading,
                        chunk_index=0,
                        text=document.text,
                        character_count=len(document.text),
                        token_count=int(sum(encoding.attention_mask)),
                        vector=np.asarray(vector, dtype=np.float32),
                    )
                )
            self._demo_embeddings = tuple(stored)
            return self._demo_embeddings

    @staticmethod
    def _source(result: RankedChunkEmbedding) -> SupportSource:
        chunk = result.embedding
        excerpt = chunk.text
        max_excerpt = 720
        if len(excerpt) > max_excerpt:
            excerpt = f"{excerpt[: max_excerpt - 1].rstrip()}..."
        return SupportSource(
            chunk_id=chunk.chunk_id,
            source_path=chunk.source_path,
            heading=chunk.heading_breadcrumb,
            excerpt=excerpt,
            text=chunk.text,
            similarity=float(result.similarity),
        )

    @staticmethod
    def _answer_confidence(retrieval_similarity: float) -> float:
        return round(max(0.0, min(1.0, retrieval_similarity)), 4)

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str):
            raise ValueError("query must be text")
        normalized = " ".join(query.split())
        if not normalized:
            raise ValueError("query must not be blank")
        if len(normalized) > 4_000:
            raise ValueError("query must not exceed 4000 characters")
        return normalized


def sources_to_json(sources: tuple[SupportSource, ...]) -> str:
    return json.dumps(
        [source.__dict__ for source in sources],
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
