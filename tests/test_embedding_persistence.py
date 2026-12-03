import hashlib
import threading
from dataclasses import replace

import numpy as np
import pytest
from sqlalchemy import event, func, select
from sqlalchemy.orm import sessionmaker

from customer_support_intelligence.db.embedding_repositories import (
    EmbeddingConflictError,
    EmbeddingModelInput,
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
def persistence_factory(tmp_path):
    engine = create_database_engine(f"sqlite:///{tmp_path / 'embedding-test.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    yield factory
    engine.dispose()


@pytest.fixture
def source_ids(persistence_factory):
    with persistence_factory.begin() as session:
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


def _chunk(document_id, revision_id, chunk_index=0, text="hello world"):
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


def _model(**overrides):
    values = {
        "model_name": "BAAI/bge-small-en-v1.5",
        "model_revision": "a" * 40,
        "fastembed_version": "0.9.1",
        "model_manifest_sha256": "b" * 64,
        "tokenizer_manifest_sha256": "c" * 64,
        "embedding_dimension": 3,
        "config": {"providers": ["CPUExecutionProvider"], "threads": 1},
    }
    values.update(overrides)
    return EmbeddingModelInput(**values)


def _persist(factory, model, chunks, vectors):
    with factory() as session:
        return persist_chunk_embeddings(session, model, chunks, vectors)


def _embedding_counts(session):
    return (
        session.scalar(select(func.count()).select_from(EmbeddingModelRecord)),
        session.scalar(select(func.count()).select_from(KnowledgeChunkRecord)),
        session.scalar(select(func.count()).select_from(ChunkEmbeddingRecord)),
    )


def test_identical_repeated_persistence_is_idempotent(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [_chunk(document_id, revision_id)]
    vectors = np.asarray([[0.25, -0.5, 1.0]], dtype=np.float32)

    first = _persist(persistence_factory, _model(), chunks, vectors)
    second = _persist(persistence_factory, _model(), chunks, vectors)

    assert first.inserted_chunks == 1
    assert first.inserted_embeddings == 1
    assert second.existing_chunks == 1
    assert second.existing_embeddings == 1
    assert second.inserted_chunks == 0
    assert second.inserted_embeddings == 0
    with persistence_factory() as session:
        model_count, chunk_count, embedding_count = _embedding_counts(session)
        stored = session.scalar(select(ChunkEmbeddingRecord))
        assert (model_count, chunk_count, embedding_count) == (1, 1, 1)
        assert stored.dimension == 3
        assert stored.vector_data == np.asarray(
            vectors[0], dtype=np.dtype("<f4")
        ).tobytes()
        assert stored.vector_sha256 == hashlib.sha256(stored.vector_data).hexdigest()


def test_same_chunk_identity_with_different_content_conflicts(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    original = _chunk(document_id, revision_id)
    _persist(persistence_factory, _model(), [original], [[0.25, -0.5, 1.0]])
    conflicting = replace(
        original,
        text="different content",
        character_count=len("different content"),
    )

    with pytest.raises(EmbeddingConflictError, match="identity conflicts"):
        _persist(
            persistence_factory,
            _model(),
            [conflicting],
            [[0.25, -0.5, 1.0]],
        )

    with persistence_factory() as session:
        assert _embedding_counts(session) == (1, 1, 1)


@pytest.mark.parametrize(
    "changes",
    [
        {"model_manifest_sha256": "d" * 64},
        {"tokenizer_manifest_sha256": "e" * 64},
    ],
)
def test_different_model_or_tokenizer_fingerprints_have_distinct_identity(
    persistence_factory, source_ids, changes
):
    document_id, revision_id = source_ids
    chunks = [_chunk(document_id, revision_id)]
    vectors = [[0.25, -0.5, 1.0]]
    first = _persist(persistence_factory, _model(), chunks, vectors)
    second = _persist(persistence_factory, _model(**changes), chunks, vectors)

    assert first.model_id != second.model_id
    assert second.inserted_chunks == 0
    assert second.existing_chunks == 1
    assert second.inserted_embeddings == 1

    with persistence_factory() as session:
        assert _embedding_counts(session) == (2, 1, 2)


def test_same_model_identity_with_different_config_conflicts(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [_chunk(document_id, revision_id)]
    vectors = [[0.25, -0.5, 1.0]]
    _persist(persistence_factory, _model(), chunks, vectors)

    with pytest.raises(EmbeddingConflictError, match="different dimension or config"):
        _persist(
            persistence_factory,
            _model(config={"providers": ["CPUExecutionProvider"], "threads": 2}),
            chunks,
            vectors,
        )

    with persistence_factory() as session:
        assert _embedding_counts(session) == (1, 1, 1)


@pytest.mark.parametrize(
    ("field", "digest"),
    [
        ("model_manifest_sha256", "g" * 64),
        ("tokenizer_manifest_sha256", "G" * 64),
    ],
)
def test_invalid_model_or_tokenizer_fingerprint_is_rejected_before_writes(
    persistence_factory, source_ids, field, digest
):
    document_id, revision_id = source_ids
    with pytest.raises(ValueError, match=field):
        _persist(
            persistence_factory,
            _model(**{field: digest}),
            [_chunk(document_id, revision_id)],
            [[0.25, -0.5, 1.0]],
        )

    with persistence_factory() as session:
        assert _embedding_counts(session) == (0, 0, 0)


def test_same_chunk_and_model_with_different_vector_conflicts(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [_chunk(document_id, revision_id)]
    _persist(persistence_factory, _model(), chunks, [[0.25, -0.5, 1.0]])

    with pytest.raises(EmbeddingConflictError, match="different vector"):
        _persist(persistence_factory, _model(), chunks, [[0.25, 0.5, 1.0]])

    with persistence_factory() as session:
        assert _embedding_counts(session) == (1, 1, 1)


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        ([[0.25, 0.5]], "shape"),
        ([[0.25, float("nan"), 1.0]], "finite"),
        ([[0.25, float("inf"), 1.0]], "finite"),
    ],
)
def test_invalid_vectors_are_rejected_before_database_writes(
    persistence_factory, source_ids, vectors, message
):
    document_id, revision_id = source_ids

    with pytest.raises(ValueError, match=message):
        _persist(
            persistence_factory,
            _model(),
            [_chunk(document_id, revision_id)],
            vectors,
        )

    with persistence_factory() as session:
        assert _embedding_counts(session) == (0, 0, 0)


def test_empty_embedding_batch_is_rejected_without_writes(
    persistence_factory,
):
    with pytest.raises(ValueError, match="embedding batch must not be empty"):
        _persist(persistence_factory, _model(), [], [])

    with persistence_factory() as session:
        assert _embedding_counts(session) == (0, 0, 0)


def test_chunk_without_token_count_is_rejected_without_writes(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    chunk_without_token_count = replace(
        _chunk(document_id, revision_id),
        token_count=None,
    )

    with pytest.raises(ValueError, match="token_count must be a positive integer"):
        _persist(
            persistence_factory,
            _model(),
            [chunk_without_token_count],
            [[0.25, -0.5, 1.0]],
        )

    with persistence_factory() as session:
        assert _embedding_counts(session) == (0, 0, 0)


def test_chunk_must_reference_its_exact_source_revision(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    bad_revision_chunk = _chunk(document_id, revision_id + 1)

    with pytest.raises(LookupError, match="Unknown knowledge document revision"):
        _persist(
            persistence_factory,
            _model(),
            [bad_revision_chunk],
            [[0.25, -0.5, 1.0]],
        )

    with persistence_factory() as session:
        assert _embedding_counts(session) == (0, 0, 0)


def test_failure_after_chunk_flush_rolls_back_model_chunks_and_embeddings(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [_chunk(document_id, revision_id)]
    vectors = [[0.25, -0.5, 1.0]]
    observed = {"chunk_insert": False, "embedding_insert": False}
    with persistence_factory() as session:
        engine = session.get_bind()

        def fail_before_embedding_insert(
            _connection, _cursor, statement, _parameters, _context, _executemany
        ):
            statement = statement.lower()
            if "insert into knowledge_chunks" in statement:
                observed["chunk_insert"] = True
            if "insert into chunk_embeddings" in statement:
                observed["embedding_insert"] = True
                raise RuntimeError("forced failure before embedding insert")

        event.listen(engine, "before_cursor_execute", fail_before_embedding_insert)
        try:
            with pytest.raises(
                RuntimeError,
                match="forced failure before embedding insert",
            ):
                persist_chunk_embeddings(session, _model(), chunks, vectors)
        finally:
            event.remove(engine, "before_cursor_execute", fail_before_embedding_insert)

    assert observed == {"chunk_insert": True, "embedding_insert": True}
    with persistence_factory() as session:
        assert _embedding_counts(session) == (0, 0, 0)


def test_mid_batch_database_failure_rolls_back_all_embedding_records(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [
        _chunk(document_id, revision_id, 0, "first chunk"),
        _chunk(document_id, revision_id, 1, "second chunk"),
    ]
    vectors = [[0.25, -0.5, 1.0], [1.0, 0.5, -0.25]]
    with persistence_factory() as session:
        engine = session.get_bind()

        def fail_after_embedding_insert(
            _connection, _cursor, statement, _parameters, _context, _executemany
        ):
            if "insert into chunk_embeddings" in statement.lower():
                raise RuntimeError("forced embedding insert failure")

        event.listen(engine, "after_cursor_execute", fail_after_embedding_insert)
        try:
            with pytest.raises(RuntimeError, match="forced embedding insert failure"):
                persist_chunk_embeddings(session, _model(), chunks, vectors)
        finally:
            event.remove(engine, "after_cursor_execute", fail_after_embedding_insert)

    with persistence_factory() as session:
        assert _embedding_counts(session) == (0, 0, 0)


def test_concurrent_identical_writes_serialize_on_sqlite(
    persistence_factory, source_ids
):
    document_id, revision_id = source_ids
    chunks = [_chunk(document_id, revision_id)]
    vectors = [[0.25, -0.5, 1.0]]
    barrier = threading.Barrier(2)
    results = []
    errors = []

    def persist():
        try:
            barrier.wait(timeout=5)
            results.append(_persist(persistence_factory, _model(), chunks, vectors))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=persist) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert len({result.model_id for result in results}) == 1
    assert sorted(result.inserted_chunks for result in results) == [0, 1]
    assert sorted(result.existing_chunks for result in results) == [0, 1]
    assert sorted(result.inserted_embeddings for result in results) == [0, 1]
    assert sorted(result.existing_embeddings for result in results) == [0, 1]
    with persistence_factory() as session:
        assert _embedding_counts(session) == (1, 1, 1)
