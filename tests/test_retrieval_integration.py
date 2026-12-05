import hashlib

import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from customer_support_intelligence.db.embedding_repositories import (
    EmbeddingModelInput,
    persist_chunk_embeddings,
)
from customer_support_intelligence.db.models import (
    Base,
    EmbeddingModelRecord,
    KnowledgeDocumentRecord,
    KnowledgeDocumentRevisionRecord,
)
from customer_support_intelligence.db.session import create_database_engine
from customer_support_intelligence.rag.chunking import DocumentChunk, _chunk_digest
from customer_support_intelligence.rag.retrieval import retrieve_similar_chunks


@pytest.fixture
def retrieval_factory(tmp_path):
    engine = create_database_engine(f"sqlite:///{tmp_path / 'similarity-read.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    yield factory
    engine.dispose()


@pytest.fixture
def source_ids(retrieval_factory):
    source_text = "# Cards\n"
    source_bytes = source_text.encode("utf-8")
    with retrieval_factory.begin() as session:
        document = KnowledgeDocumentRecord(
            source_key="guides/cards.md",
            relative_path="guides/cards.md",
        )
        session.add(document)
        session.flush()
        revision = KnowledgeDocumentRevisionRecord(
            document_id=document.id,
            revision=1,
            sha256=hashlib.sha256(source_bytes).hexdigest(),
            byte_size=len(source_bytes),
            media_type="text/markdown",
            encoding="utf-8",
            normalization_version="nfc-lf-v1",
            normalized_text=source_text,
        )
        session.add(revision)
        session.flush()
        return document.id, revision.id


def _chunk(document_id, revision_id, chunk_index, text):
    heading = "Cards"
    return DocumentChunk(
        chunk_id=_chunk_digest(
            document_id,
            revision_id,
            chunk_index,
            heading,
            text,
        ),
        document_id=document_id,
        revision_id=revision_id,
        source_path="guides/cards.md",
        heading_breadcrumb=heading,
        chunk_index=chunk_index,
        text=text,
        character_count=len(text),
        token_count=4,
    )


def _model(model_fingerprint, tokenizer_fingerprint):
    return EmbeddingModelInput(
        model_name="BAAI/bge-small-en-v1.5",
        model_revision="a" * 40,
        fastembed_version="0.9.1",
        model_manifest_sha256=model_fingerprint * 64,
        tokenizer_manifest_sha256=tokenizer_fingerprint * 64,
        embedding_dimension=3,
        config={"providers": ["CPUExecutionProvider"], "threads": 1},
    )


def _persist(factory, model, chunks, vectors):
    with factory() as session:
        return persist_chunk_embeddings(session, model, chunks, vectors)


def test_loads_selected_model_ranks_and_preserves_chunk_provenance(
    retrieval_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [
        _chunk(document_id, revision_id, 0, "Lost card instructions"),
        _chunk(document_id, revision_id, 1, "International card fees"),
    ]
    first_model = _persist(
        retrieval_factory,
        _model("b", "c"),
        chunks,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    second_model = _persist(
        retrieval_factory,
        _model("d", "e"),
        chunks,
        [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
    )

    with retrieval_factory() as session:
        results = retrieve_similar_chunks(
            session,
            model_id=first_model.model_id,
            query_embedding=[1.0, 0.0, 0.0],
            top_k=1,
        )

        assert not session.in_transaction()

    assert first_model.model_id != second_model.model_id
    assert len(results) == 1
    assert results[0].embedding.chunk_id == chunks[0].chunk_id
    assert results[0].similarity == pytest.approx(1.0)
    assert results[0].embedding.model_id == first_model.model_id
    assert results[0].embedding.document_id == document_id
    assert results[0].embedding.revision_id == revision_id
    assert results[0].embedding.source_path == "guides/cards.md"
    assert results[0].embedding.heading_breadcrumb == "Cards"
    assert results[0].embedding.text == "Lost card instructions"
    assert results[0].embedding.character_count == len("Lost card instructions")
    assert results[0].embedding.token_count == 4
    assert results[0].embedding.vector.dtype == np.dtype("<f4")


def test_known_model_without_embeddings_returns_empty_results(retrieval_factory):
    model_input = _model("b", "c")
    with retrieval_factory.begin() as session:
        model = EmbeddingModelRecord(
            model_name=model_input.model_name,
            model_revision=model_input.model_revision,
            fastembed_version=model_input.fastembed_version,
            model_manifest_sha256=model_input.model_manifest_sha256,
            tokenizer_manifest_sha256=model_input.tokenizer_manifest_sha256,
            embedding_dimension=model_input.embedding_dimension,
            vector_format=model_input.vector_format,
            config_json="{}",
        )
        session.add(model)
        session.flush()
        model_id = model.id

    with retrieval_factory() as session:
        assert (
            retrieve_similar_chunks(
                session,
                model_id=model_id,
                query_embedding=[1.0, 0.0, 0.0],
            )
            == ()
        )


def test_unknown_model_error_is_preserved(retrieval_factory):
    with retrieval_factory() as session:
        with pytest.raises(LookupError, match="Unknown embedding model"):
            retrieve_similar_chunks(
                session,
                model_id=999,
                query_embedding=[1.0, 0.0, 0.0],
            )
        assert not session.in_transaction()


@pytest.mark.parametrize(
    ("model_id", "query_embedding", "top_k", "message"),
    [
        (0, [1.0, 0.0, 0.0], 5, "model_id"),
        (1, [1.0, 0.0], 5, "same dimension"),
        (1, [np.nan, 0.0, 0.0], 5, "finite values"),
        (1, [1.0, 0.0, 0.0], -1, "top_k"),
    ],
)
def test_invalid_arguments_are_rejected(
    retrieval_factory,
    source_ids,
    model_id,
    query_embedding,
    top_k,
    message,
):
    document_id, revision_id = source_ids
    _persist(
        retrieval_factory,
        _model("b", "c"),
        [_chunk(document_id, revision_id, 0, "Lost card instructions")],
        [[1.0, 0.0, 0.0]],
    )

    with retrieval_factory() as session:
        with pytest.raises(ValueError, match=message):
            retrieve_similar_chunks(
                session,
                model_id=model_id,
                query_embedding=query_embedding,
                top_k=top_k,
            )
        assert not session.in_transaction()


def test_zero_top_k_returns_no_ranked_results(retrieval_factory, source_ids):
    document_id, revision_id = source_ids
    persisted = _persist(
        retrieval_factory,
        _model("b", "c"),
        [_chunk(document_id, revision_id, 0, "Lost card instructions")],
        [[1.0, 0.0, 0.0]],
    )
    with retrieval_factory() as session:
        results = retrieve_similar_chunks(
            session,
            model_id=persisted.model_id,
            query_embedding=[1.0, 0.0, 0.0],
            top_k=0,
        )

    assert results == ()
