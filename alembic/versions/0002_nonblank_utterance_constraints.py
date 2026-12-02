"""Reject blank persisted text and intent values.

Revision ID: 0002_nonblank_utterances
Revises: 0001_phase1_tables
"""
from alembic import op


revision = "0002_nonblank_utterances"
down_revision = "0001_phase1_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("utterances") as batch_op:
        batch_op.create_check_constraint(
            "ck_utterance_original_nonblank",
            "length(trim(original_text)) > 0",
        )
        batch_op.create_check_constraint(
            "ck_utterance_cleaned_nonblank",
            "length(trim(cleaned_text)) > 0",
        )
        batch_op.create_check_constraint(
            "ck_utterance_intent_nonblank",
            "length(trim(intent)) > 0",
        )


def downgrade() -> None:
    with op.batch_alter_table("utterances") as batch_op:
        batch_op.drop_constraint("ck_utterance_intent_nonblank", type_="check")
        batch_op.drop_constraint("ck_utterance_cleaned_nonblank", type_="check")
        batch_op.drop_constraint("ck_utterance_original_nonblank", type_="check")

