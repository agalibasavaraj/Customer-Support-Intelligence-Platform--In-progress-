from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Iterable

import pandas as pd

from customer_support_intelligence.data.labels import BANKING77_INTENTS


REQUIRED_COLUMNS = frozenset({"utterance", "intent", "split", "source_row"})
VALID_SPLITS = frozenset({"train", "test"})


@dataclass(frozen=True)
class ValidationIssue:
    row: int | None
    field: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    row_count: int
    issues: tuple[ValidationIssue, ...]

    @property
    def is_valid(self) -> bool:
        return not self.issues


class DataValidationError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        details = "; ".join(
            f"row {issue.row}: {issue.field} {issue.message}"
            if issue.row is not None
            else f"{issue.field} {issue.message}"
            for issue in report.issues
        )
        super().__init__(f"Dataset validation failed ({len(report.issues)} issue(s)): {details}")


def validate_dataframe(
    frame: pd.DataFrame,
    allowed_intents: Iterable[str] = BANKING77_INTENTS,
) -> ValidationReport:
    issues: list[ValidationIssue] = []
    columns = set(frame.columns)
    for missing in sorted(REQUIRED_COLUMNS - columns):
        issues.append(ValidationIssue(None, missing, "column is required"))
    for unexpected in sorted(columns - REQUIRED_COLUMNS):
        issues.append(ValidationIssue(None, unexpected, "column is not recognized"))
    if issues:
        return ValidationReport(len(frame), tuple(issues))

    accepted_intents = frozenset(allowed_intents)
    for index, row in frame.iterrows():
        row_number = int(index) if isinstance(index, Integral) else index
        utterance = row["utterance"]
        if not isinstance(utterance, str):
            issues.append(ValidationIssue(row_number, "utterance", "must be text"))
        elif not utterance.strip():
            issues.append(ValidationIssue(row_number, "utterance", "must not be blank"))

        intent = row["intent"]
        if not isinstance(intent, str) or intent not in accepted_intents:
            issues.append(ValidationIssue(row_number, "intent", f"has invalid label {intent!r}"))

        split = row["split"]
        if not isinstance(split, str) or split not in VALID_SPLITS:
            issues.append(ValidationIssue(row_number, "split", f"has invalid value {split!r}"))

        source_row = row["source_row"]
        if (
            isinstance(source_row, bool)
            or not isinstance(source_row, Integral)
            or source_row < 0
        ):
            issues.append(
                ValidationIssue(row_number, "source_row", "must be a non-negative integer")
            )
    return ValidationReport(len(frame), tuple(issues))


def require_valid_dataframe(
    frame: pd.DataFrame,
    allowed_intents: Iterable[str] = BANKING77_INTENTS,
) -> ValidationReport:
    report = validate_dataframe(frame, allowed_intents)
    if not report.is_valid:
        raise DataValidationError(report)
    return report

