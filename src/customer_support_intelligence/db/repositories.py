from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from customer_support_intelligence.data.cleaning import clean_utterance
from customer_support_intelligence.data.sources import DatasetProvenance
from customer_support_intelligence.data.validation import (
    DataValidationError,
    ValidationIssue,
    ValidationReport,
    validate_dataframe,
)
from customer_support_intelligence.db.models import (
    DatasetProvenanceRecord,
    EvaluationResultRecord,
    TrainingRunRecord,
    UtteranceRecord,
)


@dataclass(frozen=True)
class IngestionSummary:
    dataset_id: int
    inserted_rows: int
    existing_rows: int
    total_rows: int
    checksum: str


_PERSISTED_RECORD_FIELDS = frozenset(
    {"split", "source_row", "original_text", "cleaned_text", "intent"}
)


def _validate_persisted_records(records: list[dict[str, Any]]) -> None:
    if not records:
        raise DataValidationError(
            ValidationReport(
                row_count=0,
                issues=(ValidationIssue(None, "records", "must not be empty"),),
            )
        )

    issues: list[ValidationIssue] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            issues.append(
                ValidationIssue(index, "record", "must be a mapping of known fields")
            )
            continue
        missing = _PERSISTED_RECORD_FIELDS - set(record)
        unexpected = set(record) - _PERSISTED_RECORD_FIELDS
        issues.extend(
            ValidationIssue(index, field, "field is required")
            for field in sorted(missing)
        )
        issues.extend(
            ValidationIssue(index, field, "field is not recognized")
            for field in sorted(unexpected)
        )
    if issues:
        raise DataValidationError(ValidationReport(len(records), tuple(issues)))

    validation_frame = pd.DataFrame(
        [
            {
                "utterance": record["original_text"],
                "intent": record["intent"],
                "split": record["split"],
                "source_row": record["source_row"],
            }
            for record in records
        ]
    )
    report = validate_dataframe(validation_frame)
    issues = list(report.issues)
    for index, record in enumerate(records):
        cleaned_text = record["cleaned_text"]
        if not isinstance(cleaned_text, str) or not cleaned_text.strip():
            issues.append(
                ValidationIssue(index, "cleaned_text", "must be nonblank text")
            )
        elif isinstance(record["original_text"], str) and cleaned_text != clean_utterance(
            record["original_text"]
        ):
            issues.append(
                ValidationIssue(index, "cleaned_text", "does not match cleaned source text")
            )
    if issues:
        raise DataValidationError(ValidationReport(len(records), tuple(issues)))


def persist_dataset(
    session: Session,
    provenance: DatasetProvenance,
    records: list[dict[str, Any]],
) -> IngestionSummary:
    _validate_persisted_records(records)
    inserted = 0
    with session.begin():
        dataset = session.scalar(
            select(DatasetProvenanceRecord).where(
                DatasetProvenanceRecord.dataset_name == provenance.dataset_name,
                DatasetProvenanceRecord.revision == provenance.revision,
                DatasetProvenanceRecord.checksum == provenance.checksum,
            )
        )
        if dataset is None:
            dataset = DatasetProvenanceRecord(
                dataset_name=provenance.dataset_name,
                revision=provenance.revision,
                source_url=provenance.source_url,
                checksum=provenance.checksum,
                train_checksum=provenance.train_checksum,
                test_checksum=provenance.test_checksum,
                row_count=len(records),
            )
            session.add(dataset)
            session.flush()

        dataset_id = dataset.id
        existing_keys = set(
            session.execute(
                select(UtteranceRecord.split, UtteranceRecord.source_row).where(
                    UtteranceRecord.dataset_id == dataset_id
                )
            ).all()
        )
        new_records: list[UtteranceRecord] = []
        seen_keys: set[tuple[str, int]] = set()
        for record in records:
            key = (record["split"], record["source_row"])
            if key in seen_keys:
                raise ValueError(f"Duplicate source position in input: {key}")
            seen_keys.add(key)
            if key not in existing_keys:
                new_records.append(
                    UtteranceRecord(dataset_id=dataset_id, **record)
                )
        session.add_all(new_records)
        session.flush()
        inserted = len(new_records)
        dataset_id = dataset.id

    return IngestionSummary(
        dataset_id=dataset_id,
        inserted_rows=inserted,
        existing_rows=len(records) - inserted,
        total_rows=len(records),
        checksum=provenance.checksum,
    )


def get_dataset(
    session: Session,
    dataset_id: int | None = None,
) -> DatasetProvenanceRecord:
    statement = select(DatasetProvenanceRecord).order_by(
        DatasetProvenanceRecord.created_at.desc(),
        DatasetProvenanceRecord.id.desc(),
    )
    if dataset_id is not None:
        statement = select(DatasetProvenanceRecord).where(
            DatasetProvenanceRecord.id == dataset_id
        )
    dataset = session.scalar(statement)
    if dataset is None:
        raise LookupError("No ingested dataset found")
    return dataset


def get_utterances(
    session: Session,
    dataset_id: int,
    split: str,
) -> list[UtteranceRecord]:
    return list(
        session.scalars(
            select(UtteranceRecord)
            .where(
                UtteranceRecord.dataset_id == dataset_id,
                UtteranceRecord.split == split,
            )
            .order_by(UtteranceRecord.source_row)
        )
    )


def create_training_run(
    session: Session,
    dataset_id: int,
    model_version: str,
    config: dict[str, Any],
    validation_metrics: dict[str, Any],
    artifact_path: str,
) -> TrainingRunRecord:
    record = TrainingRunRecord(
        dataset_id=dataset_id,
        model_version=model_version,
        config_json=json.dumps(config, sort_keys=True),
        validation_metrics_json=json.dumps(validation_metrics, sort_keys=True),
        artifact_path=artifact_path,
    )
    with session.begin():
        session.add(record)
        session.flush()
        record_id = record.id
    return session.get(TrainingRunRecord, record_id)


def get_training_run(session: Session, run_id: int | None = None) -> TrainingRunRecord:
    statement = select(TrainingRunRecord).order_by(
        TrainingRunRecord.created_at.desc(), TrainingRunRecord.id.desc()
    )
    if run_id is not None:
        statement = select(TrainingRunRecord).where(TrainingRunRecord.id == run_id)
    run = session.scalar(statement)
    if run is None:
        raise LookupError("No matching training run found")
    return run


def save_evaluation(
    session: Session,
    training_run_id: int,
    split: str,
    metrics: dict[str, Any],
) -> EvaluationResultRecord:
    with session.begin():
        result = session.scalar(
            select(EvaluationResultRecord).where(
                EvaluationResultRecord.training_run_id == training_run_id,
                EvaluationResultRecord.split == split,
            )
        )
        if result is None:
            result = EvaluationResultRecord(
                training_run_id=training_run_id,
                split=split,
                metrics_json=json.dumps(metrics, sort_keys=True),
            )
            session.add(result)
        else:
            result.metrics_json = json.dumps(metrics, sort_keys=True)
        session.flush()
        result_id = result.id
    return session.get(EvaluationResultRecord, result_id)

