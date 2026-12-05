import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors

import customer_support_intelligence.rag.embeddings as embeddings
from customer_support_intelligence.db.models import (
    Base,
    KnowledgeChunkRecord,
    KnowledgeDocumentRecord,
    KnowledgeDocumentRevisionRecord,
)
from customer_support_intelligence.db.session import create_database_engine
from customer_support_intelligence.rag.chunking import (
    DocumentChunk,
    _chunk_digest,
)


@pytest.fixture(autouse=True)
def _clear_encoder_cache():
    embeddings._load_cached_bge_encoder.cache_clear()
    yield
    embeddings._load_cached_bge_encoder.cache_clear()


def _tokenizer():
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(
        [AddedToken("[CLS]", special=True), AddedToken("[SEP]", special=True)]
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer.enable_truncation(max_length=512)
    return tokenizer


def _create_artifacts(
    tmp_path,
    monkeypatch,
    *,
    model_bytes=b"temporary onnx model",
    tokenizer_bytes=b"temporary tokenizer",
):
    snapshot = tmp_path / "snapshots" / embeddings.BGE_MODEL_REVISION
    snapshot.mkdir(parents=True)
    model_path = snapshot / embeddings.BGE_MODEL_ARTIFACT
    tokenizer_path = snapshot / embeddings.BGE_TOKENIZER_ARTIFACT
    model_path.write_bytes(model_bytes)
    tokenizer_path.write_bytes(tokenizer_bytes)
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    tokenizer_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
    monkeypatch.setattr(embeddings, "BGE_MODEL_ARTIFACT_SHA256", model_sha256)
    monkeypatch.setattr(embeddings, "BGE_TOKENIZER_ARTIFACT_SHA256", tokenizer_sha256)
    return snapshot, model_sha256, tokenizer_sha256


class _FakeModel:
    def __init__(self, tokenizer, model_dir=None, outputs=None, fail_on_call=None):
        self.tokenizer = tokenizer
        self.inference_ids = []
        self.embed_calls = 0
        self.outputs = outputs
        self.fail_on_call = fail_on_call
        self._model_dir = model_dir
        self.model_description = SimpleNamespace(model_file="model_optimized.onnx")

    def embed(self, texts, batch_size, parallel):
        assert parallel is None
        self.embed_calls += 1
        if self.embed_calls == self.fail_on_call:
            raise RuntimeError("simulated failure in a later embedding batch")
        for batch_start in range(0, len(texts), batch_size):
            batch = texts[batch_start : batch_start + batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            self.inference_ids.extend([encoding.ids for encoding in encodings])
        if self.outputs is not None:
            yield from self.outputs
            return
        for encoding in self.tokenizer.encode_batch(texts):
            vector = np.zeros(embeddings.BGE_EMBEDDING_DIMENSION, dtype=np.float32)
            vector[0] = encoding.ids[1] if len(encoding.ids) > 2 else 0
            yield vector


class _FakeTextEmbedding:
    def __init__(self, tokenizer, model_dir=None, outputs=None, fail_on_call=None):
        self.model_name = embeddings.BGE_MODEL_NAME
        self.model = _FakeModel(
            tokenizer,
            model_dir,
            outputs=outputs,
            fail_on_call=fail_on_call,
        )
        self.embedding_size = embeddings.BGE_EMBEDDING_DIMENSION

    def embed(self, texts, batch_size, parallel):
        yield from self.model.embed(texts, batch_size, parallel)


def _encoder(model):
    return embeddings.FastEmbedTextEncoder(model, threads=1, batch_size=8)


def _chunk(document_id, revision_id, index, text):
    return DocumentChunk(
        chunk_id=_chunk_digest(document_id, revision_id, index, None, text),
        document_id=document_id,
        revision_id=revision_id,
        source_path="guides/test.txt",
        heading_breadcrumb=None,
        chunk_index=index,
        text=text,
        character_count=len(text),
        token_count=2,
    )


def _database_factory(tmp_path):
    engine = create_database_engine(f"sqlite:///{tmp_path / 'fastembed.db'}")
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.mark.parametrize(
    ("allow_download", "expected_local_files_only"),
    [(False, True), (True, False)],
)
def test_loader_pins_revision_cache_and_shares_inference_tokenizer(
    monkeypatch,
    tmp_path,
    allow_download,
    expected_local_files_only,
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return snapshot

    fake_embedding = _FakeTextEmbedding(_tokenizer(), snapshot)
    options = {}
    monkeypatch.setattr(embeddings, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(embeddings, "TextEmbedding", lambda **kwargs: options.update(kwargs) or fake_embedding)

    encoder = embeddings.load_bge_encoder(
        allow_download=allow_download,
        cache_dir=tmp_path / "cache",
    )

    assert calls["revision"] == embeddings.BGE_MODEL_REVISION
    assert calls["local_files_only"] is expected_local_files_only
    assert calls["cache_dir"] == str(tmp_path / "cache")
    assert options["cache_dir"] == str(tmp_path / "cache")
    assert options["specific_model_path"] == str(snapshot)
    assert options["local_files_only"] is True
    assert options["providers"] == ["CPUExecutionProvider"]
    assert options["threads"] == 1
    assert encoder.cache_dir == tmp_path / "cache"
    assert encoder.tokenizer.native_tokenizer is fake_embedding.model.tokenizer
    assert encoder.tokenizer.max_length == 512
    assert encoder.batch_size == 8


@pytest.mark.parametrize(
    ("constant_name", "message"),
    [
        ("BGE_MODEL_ARTIFACT_SHA256", "BGE model artifact SHA-256"),
        ("BGE_TOKENIZER_ARTIFACT_SHA256", "BGE tokenizer artifact SHA-256"),
    ],
)
def test_loader_rejects_bad_artifacts_before_instantiating_fastembed(
    monkeypatch, tmp_path, constant_name, message
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    monkeypatch.setattr(embeddings, constant_name, "f" * 64)
    monkeypatch.setattr(
        embeddings,
        "snapshot_download",
        lambda **_kwargs: snapshot,
    )
    instantiations = []

    def fake_text_embedding(**_kwargs):
        instantiations.append(True)
        raise AssertionError("TextEmbedding must not load unverified artifacts")

    monkeypatch.setattr(embeddings, "TextEmbedding", fake_text_embedding)

    with pytest.raises(RuntimeError, match=message):
        embeddings.load_bge_encoder(cache_dir=tmp_path / "cache")

    assert instantiations == []


def test_default_cache_is_stable_user_level_and_environment_is_override(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    assert embeddings._cache_root(None) == (
        tmp_path / "LocalAppData" / "fastembed" / "cache"
    )

    override = tmp_path / "environment-cache"
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(override))
    assert embeddings._cache_root(None) == override
    assert embeddings._cache_root(tmp_path / "explicit-cache") == (
        tmp_path / "explicit-cache"
    )


def test_model_manifest_uses_hashes_of_actual_temporary_artifacts(
    monkeypatch, tmp_path
):
    snapshot, model_sha256, tokenizer_sha256 = _create_artifacts(
        tmp_path, monkeypatch
    )
    model = _FakeTextEmbedding(_tokenizer(), snapshot)

    manifest = embeddings._build_model_manifest(model)

    assert manifest.revision == embeddings.BGE_MODEL_REVISION
    assert manifest.model_artifact.sha256 == model_sha256
    assert manifest.tokenizer_artifact.sha256 == tokenizer_sha256
    assert manifest.model_artifact.size_bytes == len(b"temporary onnx model")
    assert manifest.tokenizer_artifact.size_bytes == len(b"temporary tokenizer")
    assert len(manifest.model_manifest_sha256) == 64
    assert len(manifest.tokenizer_manifest_sha256) == 64


@pytest.mark.parametrize(
    ("artifact", "constant_name", "message"),
    [
        ("model", "BGE_MODEL_ARTIFACT_SHA256", "model artifact SHA-256"),
        ("tokenizer", "BGE_TOKENIZER_ARTIFACT_SHA256", "tokenizer artifact SHA-256"),
    ],
)
def test_model_manifest_rejects_incorrect_artifact_hashes(
    monkeypatch, tmp_path, artifact, constant_name, message
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    monkeypatch.setattr(embeddings, constant_name, "f" * 64)
    model = _FakeTextEmbedding(_tokenizer(), snapshot)

    with pytest.raises(RuntimeError, match=message):
        embeddings._build_model_manifest(model)


def test_model_manifest_rejects_incorrect_revision(tmp_path):
    snapshot = tmp_path / "snapshots" / ("b" * 40)
    snapshot.mkdir(parents=True)
    model = _FakeTextEmbedding(_tokenizer(), snapshot)

    with pytest.raises(RuntimeError, match="pinned revision"):
        embeddings._build_model_manifest(model)


def test_encoder_rejects_artifact_changes_after_initialization(
    monkeypatch, tmp_path
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    encoder = _encoder(_FakeTextEmbedding(_tokenizer(), snapshot))
    (snapshot / embeddings.BGE_TOKENIZER_ARTIFACT).write_bytes(b"changed tokenizer")

    with pytest.raises(RuntimeError, match="tokenizer artifact SHA-256"):
        _ = encoder.persistence_model


def test_encoder_rejects_text_that_would_be_truncated_before_inference(
    monkeypatch, tmp_path
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    fake_embedding = _FakeTextEmbedding(_tokenizer(), snapshot)
    encoder = _encoder(fake_embedding)

    with pytest.raises(ValueError, match="450-token embedding limit"):
        encoder.embed_texts(["hello " * 500])

    assert fake_embedding.model.inference_ids == []


def test_encoder_rejects_replaced_inference_tokenizer(monkeypatch, tmp_path):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    fake_embedding = _FakeTextEmbedding(_tokenizer(), snapshot)
    encoder = _encoder(fake_embedding)
    fake_embedding.model.tokenizer = _tokenizer()

    with pytest.raises(RuntimeError, match="tokenizer changed"):
        encoder.embed_texts(["hello"])


@pytest.mark.parametrize(
    ("texts", "outputs", "message"),
    [
        (["hello", "world"], [np.zeros(embeddings.BGE_EMBEDDING_DIMENSION)], "shape"),
        (["hello"], [np.zeros(383)], "shape"),
        (
            ["hello"],
            [np.full(embeddings.BGE_EMBEDDING_DIMENSION, np.nan)],
            "non-finite",
        ),
        (
            ["hello"],
            [np.full(embeddings.BGE_EMBEDDING_DIMENSION, np.inf)],
            "non-finite",
        ),
        (["hello"], [], "shape"),
    ],
    ids=["wrong-row-count", "wrong-dimension", "nan", "infinity", "empty-output"],
)
def test_encoder_rejects_invalid_embedding_outputs(
    monkeypatch, tmp_path, texts, outputs, message
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    fake_embedding = _FakeTextEmbedding(_tokenizer(), snapshot, outputs=outputs)
    encoder = _encoder(fake_embedding)

    with pytest.raises(RuntimeError, match=message):
        encoder.embed_texts(texts)


def test_embedding_output_order_is_preserved_across_batches(monkeypatch, tmp_path):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    tokenizer = _tokenizer()
    fake_embedding = _FakeTextEmbedding(tokenizer, snapshot)
    encoder = _encoder(fake_embedding)

    vectors = encoder.embed_texts(
        ["hello", "world", "hello world"],
        batch_size=2,
    )

    assert fake_embedding.model.inference_ids == [
        tokenizer.encode("hello").ids,
        tokenizer.encode("world").ids,
        tokenizer.encode("hello world").ids,
    ]
    assert vectors[:, 0].tolist() == [3.0, 4.0, 3.0]
    assert vectors.shape == (3, embeddings.BGE_EMBEDDING_DIMENSION)
    assert np.isfinite(vectors).all()


def test_adapter_passes_exact_manifest_chunks_and_vectors_to_repository(
    monkeypatch, tmp_path
):
    snapshot, model_sha256, tokenizer_sha256 = _create_artifacts(
        tmp_path, monkeypatch
    )
    fake_embedding = _FakeTextEmbedding(_tokenizer(), snapshot)
    encoder = embeddings.FastEmbedTextEncoder(
        fake_embedding,
        threads=1,
        batch_size=2,
        cache_dir=tmp_path / "cache",
    )
    session = object()
    chunks = [_chunk(1, 1, 0, "hello"), _chunk(1, 1, 1, "world")]
    calls = []

    def fake_persist(received_session, model, received_chunks, vectors):
        calls.append((received_session, model, tuple(received_chunks), vectors.copy()))
        return embeddings.EmbeddingPersistenceSummary(
            model_id=17,
            inserted_chunks=len(received_chunks),
            existing_chunks=0,
            inserted_embeddings=len(received_chunks),
            existing_embeddings=0,
        )

    monkeypatch.setattr(embeddings, "persist_chunk_embeddings", fake_persist)

    summary = encoder.persist_chunks(session, chunks)

    assert summary.model_id == 17
    assert summary.inserted_chunks == 2
    assert len(calls) == 1
    received_session, model_input, received_chunks, vectors = calls[0]
    assert received_session is session
    assert received_chunks == tuple(chunks)
    assert vectors.shape == (2, embeddings.BGE_EMBEDDING_DIMENSION)
    assert model_input.model_name == embeddings.BGE_MODEL_NAME
    assert model_input.model_revision == embeddings.BGE_MODEL_REVISION
    assert model_input.fastembed_version == encoder.manifest.fastembed_version
    assert model_input.model_manifest_sha256 == encoder.manifest.model_manifest_sha256
    assert (
        model_input.tokenizer_manifest_sha256
        == encoder.manifest.tokenizer_manifest_sha256
    )
    assert model_input.model_manifest_sha256 != "a" * 64
    assert model_input.tokenizer_manifest_sha256 != "b" * 64
    assert model_input.embedding_dimension == embeddings.BGE_EMBEDDING_DIMENSION
    assert model_input.config == {
        "providers": ["CPUExecutionProvider"],
        "threads": 1,
        "batch_size": 2,
        "repository": embeddings.BGE_HF_REPOSITORY,
        "model_artifact": {
            "filename": embeddings.BGE_MODEL_ARTIFACT,
            "sha256": model_sha256,
            "size_bytes": len(b"temporary onnx model"),
        },
        "tokenizer_artifact": {
            "filename": embeddings.BGE_TOKENIZER_ARTIFACT,
            "sha256": tokenizer_sha256,
            "size_bytes": len(b"temporary tokenizer"),
        },
    }


def test_adapter_sends_multiple_batches_in_chunk_order(monkeypatch, tmp_path):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    fake_embedding = _FakeTextEmbedding(_tokenizer(), snapshot)
    encoder = embeddings.FastEmbedTextEncoder(fake_embedding, batch_size=2)
    chunks = [_chunk(1, 1, index, text) for index, text in enumerate(
        ("hello", "world", "hello world")
    )]
    received = []

    def fake_persist(_session, _model, batch, vectors):
        received.append((tuple(chunk.text for chunk in batch), vectors[:, 0].tolist()))
        return embeddings.EmbeddingPersistenceSummary(
            model_id=1,
            inserted_chunks=len(batch),
            existing_chunks=0,
            inserted_embeddings=len(batch),
            existing_embeddings=0,
        )

    monkeypatch.setattr(embeddings, "persist_chunk_embeddings", fake_persist)

    encoder.persist_chunks(object(), chunks)

    assert [texts for texts, _ in received] == [
        ("hello", "world"),
        ("hello world",),
    ]
    assert [value for _, values in received for value in values] == [3.0, 4.0, 3.0]


def test_adapter_failure_in_later_batch_keeps_prior_adapter_call(
    monkeypatch, tmp_path
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    fake_embedding = _FakeTextEmbedding(_tokenizer(), snapshot)
    encoder = embeddings.FastEmbedTextEncoder(fake_embedding, batch_size=1)
    chunks = [_chunk(1, 1, index, text) for index, text in enumerate(
        ("hello", "world", "hello world")
    )]
    completed_batches = []

    def fail_second_repository_call(_session, _model, batch, _vectors):
        if len(completed_batches) == 1:
            raise RuntimeError("simulated repository failure in later batch")
        completed_batches.append(tuple(chunk.text for chunk in batch))
        return embeddings.EmbeddingPersistenceSummary(
            model_id=1,
            inserted_chunks=len(batch),
            existing_chunks=0,
            inserted_embeddings=len(batch),
            existing_embeddings=0,
        )

    monkeypatch.setattr(
        embeddings,
        "persist_chunk_embeddings",
        fail_second_repository_call,
    )

    with pytest.raises(RuntimeError, match="later batch"):
        encoder.persist_chunks(object(), chunks)

    assert completed_batches == [("hello",)]


def test_sqlite_repository_commits_each_persisted_batch_separately(
    monkeypatch, tmp_path
):
    snapshot, _, _ = _create_artifacts(tmp_path, monkeypatch)
    engine, factory = _database_factory(tmp_path)
    source_text = "hello world"
    source_bytes = source_text.encode("utf-8")
    try:
        with factory.begin() as session:
            document = KnowledgeDocumentRecord(
                source_key="guides/test.txt",
                relative_path="guides/test.txt",
            )
            session.add(document)
            session.flush()
            revision = KnowledgeDocumentRevisionRecord(
                document_id=document.id,
                revision=1,
                sha256=hashlib.sha256(source_bytes).hexdigest(),
                byte_size=len(source_bytes),
                media_type="text/plain",
                encoding="utf-8",
                normalization_version="nfc-lf-v1",
                normalized_text=source_text,
            )
            session.add(revision)
            session.flush()
            chunks = [
                _chunk(document.id, revision.id, 0, "hello"),
                _chunk(document.id, revision.id, 1, "world"),
            ]

        fake_embedding = _FakeTextEmbedding(
            _tokenizer(),
            snapshot,
            fail_on_call=2,
        )
        encoder = embeddings.FastEmbedTextEncoder(fake_embedding, batch_size=1)
        with factory() as session:
            with pytest.raises(RuntimeError, match="later embedding batch"):
                encoder.persist_chunks(session, chunks)

        with factory() as session:
            count = session.scalar(
                select(func.count()).select_from(KnowledgeChunkRecord)
            )
            stored = session.scalars(
                select(KnowledgeChunkRecord).order_by(KnowledgeChunkRecord.chunk_index)
            ).all()

        assert count == 1
        assert [chunk.text for chunk in stored] == ["hello"]
    finally:
        engine.dispose()
