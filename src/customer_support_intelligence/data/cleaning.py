from __future__ import annotations

import unicodedata

import pandas as pd


def clean_utterance(utterance: str) -> str:
    if not isinstance(utterance, str):
        raise TypeError("utterance must be a string")
    normalized = unicodedata.normalize("NFC", utterance)
    return " ".join(normalized.split())


def add_cleaned_text(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy(deep=True)
    cleaned["cleaned_text"] = cleaned["utterance"].map(clean_utterance)
    return cleaned

