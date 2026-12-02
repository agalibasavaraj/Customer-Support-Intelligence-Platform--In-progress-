import pandas as pd
import pytest
from sqlalchemy import event, func, select
from sqlalchemy.exc import IntegrityError

from customer_support_intelligence.data.ingestion import ingest_dataframe
from customer_support_intelligence.data.sources import DatasetProvenance
from customer_support_intelligence.db.models import (
    DatasetProvenanceRecord,
    UtteranceRecord,
)
from customer_support_intelligence.db.repositories import persist_dataset


def provenance():
    return DatasetProvenance(
        dataset_name="Banking77",
        revision="a" * 40,
        source_url="https://example.invalid/banking77",
        checksum="1" * 64,
        train_checksum="2" * 64,
        test_checksum="3" * 64,
    )


def valid_frame():
    return pd.DataFrame(
        [
            {
                "utterance": "  I need a physical card  ",
                "intent": "get_physical_card",
                "split": "train",
                "source_row": 0,
            }
        ]
    )


def test_repeated_ingestion_is_idempotent_and_preserves_source(session_factory):
    with session_factory() as session:
        first = ingest_dataframe(session, valid_frame(), provenance())
    with session_factory() as session:
        second = ingest_dataframe(session, valid_frame(), provenance())

    assert first.inserted_rows == 1
    assert second.inserted_rows == 0
    assert second.existing_rows == 1

    with session_factory() as session:
        dataset = session.scalar(select(DatasetProvenanceRecord))
        assert dataset.revision == "a" * 40
        assert dataset.source_url == "https://example.invalid/banking77"
        assert dataset.checksum == "1" * 64
        assert dataset.train_checksum == "2" * 64
        assert dataset.test_checksum == "3" * 64
        row = session.scalar(select(UtteranceRecord))
        assert row.original_text == "  I need a physical card  "
        assert row.cleaned_text == "I need a physical card"
        count = session.scalar(select(func.count()).select_from(UtteranceRecord))
        assert count == 1


def test_failed_ingestion_rolls_back_dataset_and_records(session_factory):
    duplicate_records = [
        {
            "split": "train",
            "source_row": 0,
            "original_text": "first",
            "cleaned_text": "first",
            "intent": "get_physical_card",
        },
        {
            "split": "train",
            "source_row": 0,
            "original_text": "duplicate source position",
            "cleaned_text": "duplicate source position",
            "intent": "get_physical_card",
        },
    ]
    with session_factory() as session:
        with pytest.raises(ValueError, match="Duplicate source position"):
            persist_dataset(session, provenance(), duplicate_records)

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(DatasetProvenanceRecord)) == 0
        assert session.scalar(select(func.count()).select_from(UtteranceRecord)) == 0


def test_database_failure_after_insert_rolls_back_all_rows(session_factory):
    with session_factory() as session:
        engine = session.get_bind()

        def fail_after_utterance_insert(
            connection, cursor, statement, parameters, context, executemany
        ):
            if "insert into utterances" in statement.lower():
                raise RuntimeError("forced failure after utterance insert")

        event.listen(engine, "after_cursor_execute", fail_after_utterance_insert)
        try:
            with pytest.raises(RuntimeError, match="after utterance insert"):
                persist_dataset(
                    session,
                    provenance(),
                    [
                        {
                            "split": "train",
                            "source_row": 0,
                            "original_text": "I need a physical card",
                            "cleaned_text": "I need a physical card",
                            "intent": "get_physical_card",
                        }
                    ],
                )
        finally:
            event.remove(engine, "after_cursor_execute", fail_after_utterance_insert)

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(DatasetProvenanceRecord)) == 0
        assert session.scalar(select(func.count()).select_from(UtteranceRecord)) == 0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("original_text", "   ", "utterance"),
        ("intent", "not_a_banking77_intent", "invalid label"),
    ],
)
def test_repository_rejects_invalid_records_before_persistence(
    session_factory, field, value, message
):
    record = {
        "split": "train",
        "source_row": 0,
        "original_text": "I need a physical card",
        "cleaned_text": "I need a physical card",
        "intent": "get_physical_card",
    }
    record[field] = value
    with session_factory() as session:
        with pytest.raises(ValueError, match=message):
            persist_dataset(session, provenance(), [record])

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(DatasetProvenanceRecord)) == 0
        assert session.scalar(select(func.count()).select_from(UtteranceRecord)) == 0


def test_invalid_rows_abort_ingestion_without_dropping_data(session_factory):
    invalid = valid_frame()
    invalid.loc[0, "utterance"] = "   "
    with session_factory() as session:
        with pytest.raises(ValueError, match="Dataset validation failed"):
            ingest_dataframe(session, invalid, provenance())
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(DatasetProvenanceRecord)) == 0


def test_database_constraints_reject_blank_persisted_text(session_factory):
    with session_factory() as session:
        dataset = DatasetProvenanceRecord(
            dataset_name="Banking77",
            revision="a" * 40,
            source_url="https://example.invalid/banking77",
            checksum="1" * 64,
            train_checksum="2" * 64,
            test_checksum="3" * 64,
            row_count=1,
        )
        session.add(dataset)
        session.flush()
        session.add(
            UtteranceRecord(
                dataset_id=dataset.id,
                split="train",
                source_row=0,
                original_text="   ",
                cleaned_text="cleaned",
                intent="get_physical_card",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

