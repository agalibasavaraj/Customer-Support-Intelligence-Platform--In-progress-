"""Add versioned knowledge-document storage.

Revision ID: 0003_knowledge_documents
Revises: 0002_nonblank_utterances
"""
from alembic import op
import sqlalchemy as sa


revision = "0003_knowledge_documents"
down_revision = "0002_nonblank_utterances"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "knowledge_documents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source_key", sa.String(length=1024), nullable=False),
        sa.Column("relative_path", sa.String(length=1024), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "length(trim(source_key)) > 0",
            name="ck_knowledge_document_source_key",
        ),
        sa.CheckConstraint(
            "length(trim(relative_path)) > 0",
            name="ck_knowledge_document_relative_path",
        ),
        sa.UniqueConstraint(
            "source_key", name="uq_knowledge_document_source_key"
        ),
    )
    op.create_table(
        "knowledge_document_revisions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("byte_size", sa.Integer(), nullable=False),
        sa.Column("media_type", sa.String(length=50), nullable=False),
        sa.Column("encoding", sa.String(length=20), nullable=False),
        sa.Column("normalization_version", sa.String(length=50), nullable=False),
        sa.Column("normalized_text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "revision > 0", name="ck_knowledge_document_revision_positive"
        ),
        sa.CheckConstraint(
            "byte_size > 0", name="ck_knowledge_document_revision_size"
        ),
        sa.CheckConstraint(
            "length(sha256) = 64", name="ck_knowledge_document_revision_sha256"
        ),
        sa.CheckConstraint(
            "media_type IN ('text/plain', 'text/markdown')",
            name="ck_knowledge_document_revision_media_type",
        ),
        sa.CheckConstraint(
            "length(trim(normalized_text)) > 0",
            name="ck_knowledge_document_revision_text",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["knowledge_documents.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "document_id", "revision", name="uq_knowledge_document_revision"
        ),
    )
    op.create_index(
        "ix_knowledge_document_revisions_document_id",
        "knowledge_document_revisions",
        ["document_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_knowledge_document_revisions_document_id",
        table_name="knowledge_document_revisions",
    )
    op.drop_table("knowledge_document_revisions")
    op.drop_table("knowledge_documents")
