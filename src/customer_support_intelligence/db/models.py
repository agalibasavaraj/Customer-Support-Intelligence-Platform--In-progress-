from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class DatasetProvenanceRecord(Base):
    __tablename__ = "dataset_provenance"
    __table_args__ = (
        UniqueConstraint(
            "dataset_name", "revision", "checksum", name="uq_dataset_revision_checksum"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_name: Mapped[str] = mapped_column(String(100), nullable=False)
    revision: Mapped[str] = mapped_column(String(100), nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    train_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    test_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    utterances: Mapped[list["UtteranceRecord"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class UtteranceRecord(Base):
    __tablename__ = "utterances"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id", "split", "source_row", name="uq_utterance_source_position"
        ),
        CheckConstraint("split IN ('train', 'test')", name="ck_utterance_split"),
        CheckConstraint("source_row >= 0", name="ck_utterance_source_row"),
        CheckConstraint(
            "length(trim(original_text)) > 0", name="ck_utterance_original_nonblank"
        ),
        CheckConstraint(
            "length(trim(cleaned_text)) > 0", name="ck_utterance_cleaned_nonblank"
        ),
        CheckConstraint("length(trim(intent)) > 0", name="ck_utterance_intent_nonblank"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("dataset_provenance.id", ondelete="CASCADE"), nullable=False, index=True
    )
    split: Mapped[str] = mapped_column(String(10), nullable=False)
    source_row: Mapped[int] = mapped_column(Integer, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    cleaned_text: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(100), nullable=False)

    dataset: Mapped[DatasetProvenanceRecord] = relationship(back_populates="utterances")


class TrainingRunRecord(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("dataset_provenance.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    validation_metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    evaluations: Mapped[list["EvaluationResultRecord"]] = relationship(
        back_populates="training_run", cascade="all, delete-orphan"
    )


class EvaluationResultRecord(Base):
    __tablename__ = "evaluation_results"
    __table_args__ = (
        UniqueConstraint("training_run_id", "split", name="uq_evaluation_run_split"),
        CheckConstraint("split IN ('validation', 'test')", name="ck_evaluation_split"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    training_run_id: Mapped[int] = mapped_column(
        ForeignKey("training_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    split: Mapped[str] = mapped_column(String(10), nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    training_run: Mapped[TrainingRunRecord] = relationship(back_populates="evaluations")


class KnowledgeDocumentRecord(Base):
    __tablename__ = "knowledge_documents"
    __table_args__ = (
        CheckConstraint(
            "length(trim(source_key)) > 0", name="ck_knowledge_document_source_key"
        ),
        CheckConstraint(
            "length(trim(relative_path)) > 0",
            name="ck_knowledge_document_relative_path",
        ),
        UniqueConstraint("source_key", name="uq_knowledge_document_source_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    relative_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    revisions: Mapped[list["KnowledgeDocumentRevisionRecord"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="KnowledgeDocumentRevisionRecord.revision",
    )


class KnowledgeDocumentRevisionRecord(Base):
    __tablename__ = "knowledge_document_revisions"
    __table_args__ = (
        CheckConstraint("revision > 0", name="ck_knowledge_document_revision_positive"),
        CheckConstraint("byte_size > 0", name="ck_knowledge_document_revision_size"),
        CheckConstraint(
            "length(sha256) = 64", name="ck_knowledge_document_revision_sha256"
        ),
        CheckConstraint(
            "media_type IN ('text/plain', 'text/markdown')",
            name="ck_knowledge_document_revision_media_type",
        ),
        CheckConstraint(
            "length(trim(normalized_text)) > 0",
            name="ck_knowledge_document_revision_text",
        ),
        UniqueConstraint(
            "document_id", "revision", name="uq_knowledge_document_revision"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    media_type: Mapped[str] = mapped_column(String(50), nullable=False)
    encoding: Mapped[str] = mapped_column(String(20), nullable=False)
    normalization_version: Mapped[str] = mapped_column(String(50), nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    document: Mapped[KnowledgeDocumentRecord] = relationship(back_populates="revisions")
    chunks: Mapped[list["KnowledgeChunkRecord"]] = relationship(
        back_populates="revision",
        cascade="all, delete-orphan",
    )


class EmbeddingModelRecord(Base):
    __tablename__ = "embedding_models"
    __table_args__ = (
        CheckConstraint(
            "length(trim(model_name)) > 0", name="ck_embedding_model_name"
        ),
        CheckConstraint(
            "length(trim(model_revision)) > 0", name="ck_embedding_model_revision"
        ),
        CheckConstraint(
            "length(trim(fastembed_version)) > 0",
            name="ck_embedding_model_fastembed_version",
        ),
        CheckConstraint(
            "length(model_manifest_sha256) = 64",
            name="ck_embedding_model_manifest_sha256",
        ),
        CheckConstraint(
            "length(tokenizer_manifest_sha256) = 64",
            name="ck_embedding_model_tokenizer_manifest_sha256",
        ),
        CheckConstraint(
            "embedding_dimension > 0", name="ck_embedding_model_dimension"
        ),
        CheckConstraint(
            "vector_format = 'float32-le'", name="ck_embedding_model_vector_format"
        ),
        CheckConstraint("length(config_json) > 0", name="ck_embedding_model_config"),
        UniqueConstraint(
            "model_name",
            "model_revision",
            "fastembed_version",
            "model_manifest_sha256",
            "tokenizer_manifest_sha256",
            name="uq_embedding_model_identity",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_revision: Mapped[str] = mapped_column(String(255), nullable=False)
    fastembed_version: Mapped[str] = mapped_column(String(50), nullable=False)
    model_manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    tokenizer_manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_format: Mapped[str] = mapped_column(String(20), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    embeddings: Mapped[list["ChunkEmbeddingRecord"]] = relationship(
        back_populates="model",
    )


class KnowledgeChunkRecord(Base):
    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        CheckConstraint("length(chunk_id) = 64", name="ck_knowledge_chunk_sha256"),
        CheckConstraint("chunk_index >= 0", name="ck_knowledge_chunk_index"),
        CheckConstraint(
            "length(trim(text)) > 0", name="ck_knowledge_chunk_text"
        ),
        CheckConstraint(
            "character_count > 0", name="ck_knowledge_chunk_character_count"
        ),
        CheckConstraint("token_count > 0", name="ck_knowledge_chunk_token_count"),
        UniqueConstraint("chunk_id", name="uq_knowledge_chunk_sha256"),
        UniqueConstraint(
            "revision_id",
            "chunk_index",
            name="uq_knowledge_chunk_revision_index",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    revision_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_document_revisions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_id: Mapped[str] = mapped_column(String(64), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    heading_breadcrumb: Mapped[str | None] = mapped_column(Text, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    character_count: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    revision: Mapped[KnowledgeDocumentRevisionRecord] = relationship(
        back_populates="chunks"
    )
    embeddings: Mapped[list["ChunkEmbeddingRecord"]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
    )


class ChunkEmbeddingRecord(Base):
    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        CheckConstraint("dimension > 0", name="ck_chunk_embedding_dimension"),
        CheckConstraint(
            "length(vector_sha256) = 64", name="ck_chunk_embedding_vector_sha256"
        ),
        UniqueConstraint(
            "chunk_record_id",
            "model_id",
            name="uq_chunk_embedding_chunk_model",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chunk_record_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_id: Mapped[int] = mapped_column(
        ForeignKey("embedding_models.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    vector_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    chunk: Mapped[KnowledgeChunkRecord] = relationship(back_populates="embeddings")
    model: Mapped[EmbeddingModelRecord] = relationship(back_populates="embeddings")


class SupportTicketRecord(Base):
    __tablename__ = "support_tickets"
    __table_args__ = (
        CheckConstraint(
            "length(trim(query)) > 0", name="ck_support_ticket_query_nonblank"
        ),
        CheckConstraint(
            "length(trim(intent)) > 0", name="ck_support_ticket_intent_nonblank"
        ),
        CheckConstraint(
            "status IN ('open', 'in_progress', 'resolved')",
            name="ck_support_ticket_status",
        ),
        CheckConstraint(
            "classification_confidence >= 0 AND classification_confidence <= 1",
            name="ck_support_ticket_classification_confidence",
        ),
        CheckConstraint(
            "answer_confidence >= 0 AND answer_confidence <= 1",
            name="ck_support_ticket_answer_confidence",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(100), nullable=False)
    classification_confidence: Mapped[float] = mapped_column(nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    answer_confidence: Mapped[float] = mapped_column(nullable=False)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    retrieval_mode: Mapped[str] = mapped_column(
        String(40), nullable=False, default="demo-semantic"
    )
    generation_mode: Mapped[str] = mapped_column(
        String(40), nullable=False, default="retrieval-assisted"
    )
    citations_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    sources_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="open", index=True
    )
    agent_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

