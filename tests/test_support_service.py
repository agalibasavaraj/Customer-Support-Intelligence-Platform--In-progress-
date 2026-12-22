from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from customer_support_intelligence.config import Settings
from customer_support_intelligence.db.models import Base
from customer_support_intelligence.db.embedding_repositories import (
    StoredChunkEmbedding,
)
from customer_support_intelligence.db.session import create_database_engine
from customer_support_intelligence.ml.predict import LoadedModel
from customer_support_intelligence.rag.demo_knowledge import DEMO_KNOWLEDGE
from customer_support_intelligence.rag.generation import (
    GeneratedResponse,
    GeminiGenerationError,
)
from customer_support_intelligence.rag.service import (
    SupportAnalysis,
    SupportAnalysisError,
    SupportIntelligenceService,
)
from customer_support_intelligence.rag.similarity import RankedChunkEmbedding


class _Classifier:
    classes_ = np.asarray(["lost_or_stolen_card", "transfer_timing"])

    def predict_proba(self, texts):
        assert len(texts) == 1
        return np.asarray([[0.91, 0.09]])


class _Tokenizer:
    def encode(self, text):
        return SimpleNamespace(attention_mask=[1] * max(1, len(text.split())))


class _Encoder:
    tokenizer = _Tokenizer()
    manifest = SimpleNamespace(revision="a" * 40)

    def __init__(self, *, relevant: bool = True):
        self.relevant = relevant

    def embed_texts(self, texts):
        vectors = []
        for text in texts:
            vector = np.zeros(384, dtype=np.float32)
            if self.relevant and "lost" in text.lower():
                vector[0] = 1.0
            elif self.relevant and "stolen" in text.lower():
                vector[0] = 1.0
            elif not self.relevant:
                vector[3 if "orbital" in text.lower() else 2] = 1.0
            vectors.append(vector)
        return np.asarray(vectors)


class _AnswerGenerator:
    def __init__(self, *, error=None, abstain=False):
        self.calls = 0
        self.error = error
        self.abstain = abstain

    def generate(self, *, query, intent, sources):
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.abstain:
            return GeneratedResponse("", (), True)
        return GeneratedResponse(
            answer=f"Fictional generated answer for: {query}",
            cited_source_ids=(sources[0].chunk_id,),
            abstained=False,
        )


@pytest.fixture
def support_factory(tmp_path):
    engine = create_database_engine(f"sqlite:///{tmp_path / 'support.db'}")
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    engine.dispose()


def _service(tmp_path, *, relevant=True, answer_generator=None):
    encoder = _Encoder(relevant=relevant)
    return SupportIntelligenceService(
        Settings(
            database_url=f"sqlite:///{tmp_path / 'support.db'}",
            model_dir=Path("models"),
            retrieval_min_similarity=0.5,
            demo_fallback_enabled=True,
        ),
        model_loader=lambda *_: LoadedModel(
            pipeline=_Classifier(),
            metadata={},
            artifact_path=Path("models/test.joblib"),
        ),
        encoder_loader=lambda **_: encoder,
        answer_generator=answer_generator,
    )


def test_analyzes_query_with_real_ranking_and_source_attribution(
    tmp_path, support_factory
):
    generator = _AnswerGenerator()
    analysis = _service(tmp_path, answer_generator=generator).analyze(
        "I lost my card while travelling",
        support_factory,
    )

    assert analysis.intent == "lost_or_stolen_card"
    assert analysis.classification_confidence == pytest.approx(0.91)
    assert analysis.abstained is False
    assert analysis.retrieval_mode == "demo-semantic"
    assert analysis.sources
    assert analysis.sources[0].source_path == DEMO_KNOWLEDGE[0].source_path
    assert analysis.sources[0].text == DEMO_KNOWLEDGE[0].text
    assert analysis.generation_mode == "gemini"
    assert analysis.citations == (analysis.sources[0].chunk_id,)
    assert "Fictional generated answer" in analysis.answer
    assert 0.0 < analysis.answer_confidence <= 1.0
    assert generator.calls == 1


def test_abstains_when_retrieval_has_no_relevant_evidence(tmp_path, support_factory):
    generator = _AnswerGenerator()
    analysis = _service(
        tmp_path,
        relevant=False,
        answer_generator=generator,
    ).analyze(
        "How can I restart the orbital satellite?",
        support_factory,
    )

    assert analysis.abstained is True
    assert analysis.sources == ()
    assert analysis.answer_confidence == 0.0
    assert "human support agent" in analysis.answer
    assert generator.calls == 0


@pytest.mark.parametrize(
    ("similarity", "expected_abstention"),
    [(0.452, True), (0.726, False)],
)
def test_default_threshold_rejects_weak_retrieval_before_generation(
    tmp_path, support_factory, monkeypatch, similarity, expected_abstention
):
    generator = _AnswerGenerator()
    service = _service(tmp_path, answer_generator=generator)
    service.settings = replace(
        service.settings,
        retrieval_min_similarity=Settings().retrieval_min_similarity,
    )
    text = "Fictional, non-authoritative card guidance."
    embedding = StoredChunkEmbedding(
        model_id=1,
        chunk_id="a" * 64,
        document_id=1,
        revision_id=1,
        source_path="demo/card.md",
        heading_breadcrumb="Fictional card guidance",
        chunk_index=0,
        text=text,
        character_count=len(text),
        token_count=5,
        vector=np.ones(384, dtype=np.float32),
    )
    monkeypatch.setattr(
        service,
        "_retrieve",
        lambda *_args: (
            (RankedChunkEmbedding(embedding=embedding, similarity=similarity),),
            "persisted-semantic",
        ),
    )

    analysis = service.analyze("A fictional customer request", support_factory)

    assert analysis.abstained is expected_abstention
    assert generator.calls == (0 if expected_abstention else 1)


def test_abstains_when_gemini_cannot_ground_an_answer(tmp_path, support_factory):
    generator = _AnswerGenerator(abstain=True)
    analysis = _service(tmp_path, answer_generator=generator).analyze(
        "I lost my card",
        support_factory,
    )

    assert analysis.abstained is True
    assert analysis.generation_mode == "gemini-abstained"
    assert analysis.citations == ()


def test_provider_failure_is_reported_without_a_fallback(tmp_path, support_factory):
    generator = _AnswerGenerator(
        error=GeminiGenerationError("rate_limited", "Provider rate limit reached.")
    )
    with pytest.raises(SupportAnalysisError) as caught:
        _service(tmp_path, answer_generator=generator).analyze(
            "I lost my card",
            support_factory,
        )
    assert caught.value.code == "rate_limited"


@pytest.mark.parametrize("query", ["", "   ", "x" * 4_001])
def test_rejects_invalid_queries_before_model_or_database_calls(
    tmp_path, support_factory, query
):
    with pytest.raises(ValueError):
        _service(tmp_path).analyze(query, support_factory)
