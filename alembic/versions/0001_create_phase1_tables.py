"""Create Phase 1 dataset and model tracking tables.

Revision ID: 0001_phase1_tables
Revises:
"""
from alembic import op
import sqlalchemy as sa


revision = "0001_phase1_tables"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_provenance",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("dataset_name", sa.String(length=100), nullable=False),
        sa.Column("revision", sa.String(length=100), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("checksum", sa.String(length=64), nullable=False),
        sa.Column("train_checksum", sa.String(length=64), nullable=False),
        sa.Column("test_checksum", sa.String(length=64), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "dataset_name", "revision", "checksum", name="uq_dataset_revision_checksum"
        ),
    )
    op.create_table(
        "utterances",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("split", sa.String(length=10), nullable=False),
        sa.Column("source_row", sa.Integer(), nullable=False),
        sa.Column("original_text", sa.Text(), nullable=False),
        sa.Column("cleaned_text", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(length=100), nullable=False),
        sa.CheckConstraint("split IN ('train', 'test')", name="ck_utterance_split"),
        sa.CheckConstraint("source_row >= 0", name="ck_utterance_source_row"),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["dataset_provenance.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "dataset_id", "split", "source_row", name="uq_utterance_source_position"
        ),
    )
    op.create_index("ix_utterances_dataset_id", "utterances", ["dataset_id"])
    op.create_table(
        "training_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.String(length=100), nullable=False),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("validation_metrics_json", sa.Text(), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["dataset_provenance.id"], ondelete="RESTRICT"
        ),
    )
    op.create_index("ix_training_runs_dataset_id", "training_runs", ["dataset_id"])
    op.create_table(
        "evaluation_results",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("training_run_id", sa.Integer(), nullable=False),
        sa.Column("split", sa.String(length=10), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "split IN ('validation', 'test')", name="ck_evaluation_split"
        ),
        sa.ForeignKeyConstraint(
            ["training_run_id"], ["training_runs.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint("training_run_id", "split", name="uq_evaluation_run_split"),
    )
    op.create_index(
        "ix_evaluation_results_training_run_id",
        "evaluation_results",
        ["training_run_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_evaluation_results_training_run_id", table_name="evaluation_results"
    )
    op.drop_table("evaluation_results")
    op.drop_index("ix_training_runs_dataset_id", table_name="training_runs")
    op.drop_table("training_runs")
    op.drop_index("ix_utterances_dataset_id", table_name="utterances")
    op.drop_table("utterances")
    op.drop_table("dataset_provenance")

