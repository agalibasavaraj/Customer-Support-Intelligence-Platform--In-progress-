import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from customer_support_intelligence.db.embedding_repositories import (
    EmbeddingModelInput,
    persist_chunk_embeddings,
)
from customer_support_intelligence.db.models import (
    ChunkEmbeddingRecord,
    KnowledgeChunkRecord,
)
from customer_support_intelligence.data.knowledge_indexing import (
    index_knowledge_base,
)
from customer_support_intelligence.data.knowledge_ingestion import (
    ingest_knowledge_document,
)
from customer_support_intelligence.rag.retrieval import retrieve_similar_chunks


class _FakeEncoder:
    def __init__(self):
        self.tokenizer = Tokenizer(
            models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
        )
        self.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.persistence_model = EmbeddingModelInput(
            model_name="test/fixture",
            model_revision="revision-1",
            fastembed_version="test",
            model_manifest_sha256="a" * 64,
            tokenizer_manifest_sha256="b" * 64,
            embedding_dimension=3,
            config={"provider": "unit-test"},
        )

    def embed_texts(self, texts, *, batch_size=None):
        del batch_size
        return np.asarray(
            [[float(len(text)), 1.0, 0.0] for text in texts],
            dtype=np.float32,
        )

    def persist_chunks(self, session, chunks, *, batch_size=None):
        del batch_size
        chunks = tuple(chunks)
        return persist_chunk_embeddings(
            session,
            self.persistence_model,
            chunks,
            self.embed_texts([chunk.text for chunk in chunks]),
        )


def test_indexing_persists_embeddings_and_is_repeatable(
    session_factory, tmp_path
):
    root = tmp_path / "knowledge"
    source = root / "demo" / "guide.md"
    source.parent.mkdir(parents=True)
    source.write_text(
        "# Fictional Demo\n\n"
        "This content is fictional and non-authoritative. "
        "It exists only to validate deterministic semantic indexing.\n",
        encoding="utf-8",
    )
    encoder = _FakeEncoder()

    first = index_knowledge_base(session_factory, root, encoder)
    second = index_knowledge_base(session_factory, root, encoder)

    assert len(first) == 1
    assert first[0].document_status == "ingested"
    assert first[0].inserted_chunks >= 1
    assert first[0].inserted_embeddings == first[0].inserted_chunks
    assert second[0].document_status == "unchanged"
    assert second[0].inserted_chunks == 0
    assert second[0].inserted_embeddings == 0

    with session_factory() as session:
        assert session.query(KnowledgeChunkRecord).count() == first[0].chunk_count
        assert (
            session.query(ChunkEmbeddingRecord).count()
            == first[0].chunk_count
        )


def test_retrieval_excludes_superseded_and_unindexed_revisions(
    session_factory, tmp_path
):
    root = tmp_path / "knowledge"
    root.mkdir()
    source = root / "guide.md"
    source.write_text(
        "# Fictional guide\n\nOld, non-authoritative instructions.",
        encoding="utf-8",
    )
    encoder = _FakeEncoder()
    index_knowledge_base(session_factory, root, encoder)
    with session_factory() as session:
        model_id = session.query(ChunkEmbeddingRecord.model_id).first()[0]

    source.write_text(
        "# Fictional guide\n\nNew, non-authoritative instructions.",
        encoding="utf-8",
    )
    with session_factory() as session:
        ingest_knowledge_document(session, root, "guide.md")
    with session_factory() as session:
        assert retrieve_similar_chunks(
            session,
            model_id=model_id,
            query_embedding=[1.0, 0.0, 0.0],
            latest_revision_only=True,
        ) == ()

    index_knowledge_base(session_factory, root, encoder)
    with session_factory() as session:
        results = retrieve_similar_chunks(
            session,
            model_id=model_id,
            query_embedding=[1.0, 0.0, 0.0],
            latest_revision_only=True,
        )
    assert results
    assert all("New, non-authoritative" in result.embedding.text for result in results)
