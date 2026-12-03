import hashlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from sqlalchemy import event, select
from sqlalchemy.orm import sessionmaker

from customer_support_intelligence.db.embedding_repositories import (
    EmbeddingModelInput,
    StoredEmbeddingIntegrityError,
    load_embeddings_for_model,
    persist_chunk_embeddings,
)
from customer_support_intelligence.db.models import (
    Base,
    ChunkEmbeddingRecord,
    EmbeddingModelRecord,
    KnowledgeChunkRecord,
    KnowledgeDocumentRecord,
    KnowledgeDocumentRevisionRecord,
)
from customer_support_intelligence.db.session import create_database_engine
from customer_support_intelligence.rag.chunking import DocumentChunk, _chunk_digest


@pytest.fixture
def retrieval_factory(tmp_path):
    engine = create_database_engine(f"sqlite:///{tmp_path / 'embedding-read.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    yield factory
    engine.dispose()


@pytest.fixture
def source_ids(retrieval_factory):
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
            sha256=hashlib.sha256(b"# Cards\n").hexdigest(),
            byte_size=len(b"# Cards\n"),
            media_type="text/markdown",
            encoding="utf-8",
            normalization_version="nfc-lf-v1",
            normalized_text="# Cards\n",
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


def _model(model_fingerprint="b", tokenizer_fingerprint="c"):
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


def _persist_one_embedding(factory, source_ids):
    document_id, revision_id = source_ids
    result = _persist(
        factory,
        _model(),
        [_chunk(document_id, revision_id, 0, "Card blocked abroad")],
        [[0.25, -0.5, 1.0]],
    )
    return result.model_id


def test_loads_selected_model_vectors_with_complete_provenance(
    retrieval_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [
        _chunk(document_id, revision_id, 0, "Lost card instructions"),
        _chunk(document_id, revision_id, 1, "International card fees"),
    ]
    first_model = _persist(
        retrieval_factory,
        _model(),
        chunks,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    second_model = _persist(
        retrieval_factory,
        _model(model_fingerprint="d"),
        chunks,
        [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
    )

    statements_in_transaction = []
    with retrieval_factory() as session:
        engine = session.get_bind()

        def observe_select(
            _connection, _cursor, statement, _parameters, _context, _executemany
        ):
            if statement.lstrip().lower().startswith("select"):
                statements_in_transaction.append(session.in_transaction())

        event.listen(engine, "before_cursor_execute", observe_select)
        try:
            results = load_embeddings_for_model(
                session,
                model_id=first_model.model_id,
            )
        finally:
            event.remove(engine, "before_cursor_execute", observe_select)

        assert not session.in_transaction()

    assert statements_in_transaction == [True]
    assert len(results) == 2
    assert all(result.model_id == first_model.model_id for result in results)
    assert first_model.model_id != second_model.model_id
    assert [result.chunk_id for result in results] == sorted(
        chunk.chunk_id for chunk in chunks
    )
    expected_vectors = {
        chunks[0].chunk_id: np.asarray([1.0, 0.0, 0.0], dtype="<f4"),
        chunks[1].chunk_id: np.asarray([0.0, 1.0, 0.0], dtype="<f4"),
    }
    for result in results:
        assert result.document_id == document_id
        assert result.revision_id == revision_id
        assert result.source_path == "guides/cards.md"
        assert result.heading_breadcrumb == "Cards"
        assert result.character_count == len(result.text)
        assert result.token_count == 4
        assert result.vector.dtype == np.dtype("<f4")
        np.testing.assert_array_equal(result.vector, expected_vectors[result.chunk_id])


def _read_session_with_token_count(source_ids, token_count):
    document_id, revision_id = source_ids
    text = "Character-based chunk"
    chunk = DocumentChunk(
        chunk_id=_chunk_digest(document_id, revision_id, 0, None, text),
        document_id=document_id,
        revision_id=revision_id,
        source_path="guides/cards.md",
        heading_breadcrumb=None,
        chunk_index=0,
        text=text,
        character_count=len(text),
        token_count=token_count,
    )
    vector_data = np.asarray([0.25, -0.5, 1.0], dtype="<f4").tobytes()
    row = (
        SimpleNamespace(id=1, embedding_dimension=3, vector_format="float32-le"),
        SimpleNamespace(
            id=1,
            dimension=3,
            vector_data=vector_data,
            vector_sha256=hashlib.sha256(vector_data).hexdigest(),
        ),
        SimpleNamespace(
            chunk_id=chunk.chunk_id,
            revision_id=chunk.revision_id,
            chunk_index=chunk.chunk_index,
            heading_breadcrumb=chunk.heading_breadcrumb,
            text=chunk.text,
            character_count=chunk.character_count,
            token_count=chunk.token_count,
        ),
        SimpleNamespace(id=revision_id, document_id=document_id),
        SimpleNamespace(id=document_id, relative_path=chunk.source_path),
    )
    session = Mock()
    session.begin.return_value = nullcontext()
    session.execute.return_value.all.return_value = [row]
    return session


def test_character_chunk_with_none_token_count_is_rejected(source_ids):
    session = _read_session_with_token_count(source_ids, None)

    with pytest.raises(
        StoredEmbeddingIntegrityError,
        match="inconsistent text metadata",
    ):
        load_embeddings_for_model(session, model_id=1)


@pytest.mark.parametrize("token_count", [True, False, "4", 4.0, 0, -1])
def test_invalid_non_none_token_counts_are_rejected(source_ids, token_count):
    session = _read_session_with_token_count(source_ids, token_count)

    with pytest.raises(
        StoredEmbeddingIntegrityError,
        match="inconsistent text metadata",
    ):
        load_embeddings_for_model(session, model_id=1)


def test_existing_model_without_embeddings_returns_empty_and_unknown_model_errors(
    retrieval_factory,
):
    with retrieval_factory.begin() as session:
        model = EmbeddingModelRecord(
            model_name="BAAI/bge-small-en-v1.5",
            model_revision="a" * 40,
            fastembed_version="0.9.1",
            model_manifest_sha256="b" * 64,
            tokenizer_manifest_sha256="c" * 64,
            embedding_dimension=3,
            vector_format="float32-le",
            config_json="{}",
        )
        session.add(model)
        session.flush()
        model_id = model.id

    with retrieval_factory() as session:
        assert load_embeddings_for_model(session, model_id=model_id) == ()
        with pytest.raises(LookupError, match="Unknown embedding model"):
            load_embeddings_for_model(session, model_id=model_id + 1)


def test_invalid_vector_digest_is_rejected(
    retrieval_factory, source_ids
):
    model_id = _persist_one_embedding(retrieval_factory, source_ids)
    with retrieval_factory.begin() as session:
        stored = session.scalar(select(ChunkEmbeddingRecord))
        stored.vector_sha256 = "0" * 64

    with retrieval_factory() as session:
        with pytest.raises(StoredEmbeddingIntegrityError, match="SHA-256"):
            load_embeddings_for_model(session, model_id=model_id)
        assert not session.in_transaction()
        assert (
            session.scalar(
                select(EmbeddingModelRecord).where(
                    EmbeddingModelRecord.id == model_id
                )
            )
            is not None
        )


def test_incorrect_vector_byte_length_is_rejected(
    retrieval_factory, source_ids
):
    model_id = _persist_one_embedding(retrieval_factory, source_ids)
    corrupted_data = b"\x00" * 11
    with retrieval_factory.begin() as session:
        stored = session.scalar(select(ChunkEmbeddingRecord))
        stored.vector_data = corrupted_data
        stored.vector_sha256 = hashlib.sha256(corrupted_data).hexdigest()

    with retrieval_factory() as session:
        with pytest.raises(StoredEmbeddingIntegrityError, match="vector bytes"):
            load_embeddings_for_model(session, model_id=model_id)


def test_embedding_dimension_mismatch_is_rejected(
    retrieval_factory, source_ids
):
    model_id = _persist_one_embedding(retrieval_factory, source_ids)
    with retrieval_factory.begin() as session:
        stored = session.scalar(select(ChunkEmbeddingRecord))
        stored.dimension = 2

    with retrieval_factory() as session:
        with pytest.raises(StoredEmbeddingIntegrityError, match="dimension"):
            load_embeddings_for_model(session, model_id=model_id)


def test_chunk_content_inconsistent_with_identity_is_rejected(
    retrieval_factory, source_ids
):
    model_id = _persist_one_embedding(retrieval_factory, source_ids)
    with retrieval_factory.begin() as session:
        stored = session.scalar(select(KnowledgeChunkRecord))
        stored.text = "Altered content"
        stored.character_count = len(stored.text)

    with retrieval_factory() as session:
        with pytest.raises(
            StoredEmbeddingIntegrityError,
            match="identity conflicts with its provenance or content",
        ):
            load_embeddings_for_model(session, model_id=model_id)


def test_revision_relinked_to_another_document_is_rejected(
    retrieval_factory, source_ids
):
    _, revision_id = source_ids
    model_id = _persist_one_embedding(retrieval_factory, source_ids)
    with retrieval_factory.begin() as session:
        other_document = KnowledgeDocumentRecord(
            source_key="guides/other.md",
            relative_path="guides/other.md",
        )
        session.add(other_document)
        session.flush()
        revision = session.get(KnowledgeDocumentRevisionRecord, revision_id)
        revision.document_id = other_document.id

    with retrieval_factory() as session:
        with pytest.raises(
            StoredEmbeddingIntegrityError,
            match="identity conflicts with its provenance or content",
        ):
            load_embeddings_for_model(session, model_id=model_id)


def test_non_finite_stored_vector_is_rejected(
    retrieval_factory, source_ids
):
    model_id = _persist_one_embedding(retrieval_factory, source_ids)
    corrupted_data = np.asarray([np.nan, 0.0, 1.0], dtype="<f4").tobytes()
    with retrieval_factory.begin() as session:
        stored = session.scalar(select(ChunkEmbeddingRecord))
        stored.vector_data = corrupted_data
        stored.vector_sha256 = hashlib.sha256(corrupted_data).hexdigest()

    with retrieval_factory() as session:
        with pytest.raises(StoredEmbeddingIntegrityError, match="non-finite"):
            load_embeddings_for_model(session, model_id=model_id)
