"""Add model, chunk, and embedding persistence tables.

Revision ID: 0004_embedding_storage
Revises: 0003_knowledge_documents
"""
from alembic import op
import sqlalchemy as sa


revision = "0004_embedding_storage"
down_revision = "0003_knowledge_documents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "embedding_models",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model_name", sa.String(length=255), nullable=False),
        sa.Column("model_revision", sa.String(length=255), nullable=False),
        sa.Column("fastembed_version", sa.String(length=50), nullable=False),
        sa.Column("model_manifest_sha256", sa.String(length=64), nullable=False),
        sa.Column("tokenizer_manifest_sha256", sa.String(length=64), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("vector_format", sa.String(length=20), nullable=False),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "length(trim(model_name)) > 0", name="ck_embedding_model_name"
        ),
        sa.CheckConstraint(
            "length(trim(model_revision)) > 0", name="ck_embedding_model_revision"
        ),
        sa.CheckConstraint(
            "length(trim(fastembed_version)) > 0",
            name="ck_embedding_model_fastembed_version",
        ),
        sa.CheckConstraint(
            "length(model_manifest_sha256) = 64",
            name="ck_embedding_model_manifest_sha256",
        ),
        sa.CheckConstraint(
            "length(tokenizer_manifest_sha256) = 64",
            name="ck_embedding_model_tokenizer_manifest_sha256",
        ),
        sa.CheckConstraint(
            "embedding_dimension > 0", name="ck_embedding_model_dimension"
        ),
        sa.CheckConstraint(
            "vector_format = 'float32-le'", name="ck_embedding_model_vector_format"
        ),
        sa.CheckConstraint("length(config_json) > 0", name="ck_embedding_model_config"),
        sa.UniqueConstraint(
            "model_name",
            "model_revision",
            "fastembed_version",
            "model_manifest_sha256",
            "tokenizer_manifest_sha256",
            name="uq_embedding_model_identity",
        ),
    )
    op.create_table(
        "knowledge_chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("revision_id", sa.Integer(), nullable=False),
        sa.Column("chunk_id", sa.String(length=64), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("heading_breadcrumb", sa.Text(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("character_count", sa.Integer(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("length(chunk_id) = 64", name="ck_knowledge_chunk_sha256"),
        sa.CheckConstraint("chunk_index >= 0", name="ck_knowledge_chunk_index"),
        sa.CheckConstraint(
            "length(trim(text)) > 0", name="ck_knowledge_chunk_text"
        ),
        sa.CheckConstraint(
            "character_count > 0", name="ck_knowledge_chunk_character_count"
        ),
        sa.CheckConstraint("token_count > 0", name="ck_knowledge_chunk_token_count"),
        sa.ForeignKeyConstraint(
            ["revision_id"],
            ["knowledge_document_revisions.id"],
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("chunk_id", name="uq_knowledge_chunk_sha256"),
        sa.UniqueConstraint(
            "revision_id",
            "chunk_index",
            name="uq_knowledge_chunk_revision_index",
        ),
    )
    op.create_index(
        "ix_knowledge_chunks_revision_id",
        "knowledge_chunks",
        ["revision_id"],
    )
    op.create_table(
        "chunk_embeddings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("chunk_record_id", sa.Integer(), nullable=False),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("vector_data", sa.LargeBinary(), nullable=False),
        sa.Column("vector_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("dimension > 0", name="ck_chunk_embedding_dimension"),
        sa.CheckConstraint(
            "length(vector_sha256) = 64", name="ck_chunk_embedding_vector_sha256"
        ),
        sa.ForeignKeyConstraint(
            ["chunk_record_id"], ["knowledge_chunks.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["model_id"], ["embedding_models.id"], ondelete="RESTRICT"
        ),
        sa.UniqueConstraint(
            "chunk_record_id",
            "model_id",
            name="uq_chunk_embedding_chunk_model",
        ),
    )
    op.create_index(
        "ix_chunk_embeddings_chunk_record_id",
        "chunk_embeddings",
        ["chunk_record_id"],
    )
    op.create_index(
        "ix_chunk_embeddings_model_id",
        "chunk_embeddings",
        ["model_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_chunk_embeddings_model_id", table_name="chunk_embeddings")
    op.drop_index(
        "ix_chunk_embeddings_chunk_record_id",
        table_name="chunk_embeddings",
    )
    op.drop_table("chunk_embeddings")
    op.drop_index("ix_knowledge_chunks_revision_id", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")
    op.drop_table("embedding_models")
