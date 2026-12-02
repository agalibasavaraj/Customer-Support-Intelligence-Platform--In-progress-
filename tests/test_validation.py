import pandas as pd
import pytest

from customer_support_intelligence.data.validation import validate_dataframe
from customer_support_intelligence.data.sources import load_banking77


def frame(**overrides):
    row = {
        "utterance": "  I need a new card ",
        "intent": "get_physical_card",
        "split": "train",
        "source_row": 0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_reports_missing_and_unexpected_columns():
    missing = validate_dataframe(frame().drop(columns=["intent"]))
    assert any(issue.field == "intent" for issue in missing.issues)

    invalid = frame().assign(unexpected="value")
    report = validate_dataframe(invalid)
    assert any(issue.field == "unexpected" for issue in report.issues)


def test_reports_null_and_blank_utterances():
    rows = pd.DataFrame(
        [
            {
                "utterance": None,
                "intent": "get_physical_card",
                "split": "train",
                "source_row": 0,
            },
            {
                "utterance": "   ",
                "intent": "get_physical_card",
                "split": "train",
                "source_row": 1,
            },
        ]
    )
    report = validate_dataframe(rows)
    assert sum(issue.field == "utterance" for issue in report.issues) == 2


def test_reports_invalid_intent_and_split():
    report = validate_dataframe(
        frame(intent="not_a_banking77_intent", split="validation")
    )
    assert any(issue.field == "intent" for issue in report.issues)
    assert any(issue.field == "split" for issue in report.issues)


def test_csv_loader_rejects_missing_or_unexpected_columns(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text("text,category,unexpected\nhi,get_physical_card,x\n", encoding="utf-8")
    test.write_text("text,category\nhello,get_physical_card\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid CSV columns"):
        load_banking77(train, test)

