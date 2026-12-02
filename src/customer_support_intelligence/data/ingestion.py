from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from customer_support_intelligence.data.cleaning import add_cleaned_text
from customer_support_intelligence.data.sources import (
    DatasetProvenance,
    load_banking77,
    provenance_for_files,
)
from customer_support_intelligence.data.validation import (
    require_valid_dataframe,
)
from customer_support_intelligence.db.repositories import (
    IngestionSummary,
    persist_dataset,
)


def prepare_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    require_valid_dataframe(frame)
    prepared = add_cleaned_text(frame)
    return [
        {
            "split": str(row.split),
            "source_row": int(row.source_row),
            "original_text": row.utterance,
            "cleaned_text": row.cleaned_text,
            "intent": row.intent,
        }
        for row in prepared.itertuples(index=False)
    ]


def ingest_banking77_files(
    session: Session,
    train_path: Path,
    test_path: Path,
    revision: str,
    source_url: str,
) -> IngestionSummary:
    frame = load_banking77(train_path, test_path)
    records = prepare_records(frame)
    provenance = provenance_for_files(
        train_path,
        test_path,
        revision=revision,
        source_url=source_url,
    )
    return persist_dataset(session, provenance, records)


def ingest_dataframe(
    session: Session,
    frame: pd.DataFrame,
    provenance: DatasetProvenance,
) -> IngestionSummary:
    return persist_dataset(session, provenance, prepare_records(frame))

