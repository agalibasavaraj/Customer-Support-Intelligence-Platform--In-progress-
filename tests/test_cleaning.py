import pandas as pd

from customer_support_intelligence.data.cleaning import add_cleaned_text


def test_cleaning_preserves_original_and_stores_separate_value():
    source = pd.DataFrame(
        [{"utterance": "  Cafe\u0301\t card  ", "intent": "get_physical_card"}]
    )

    cleaned = add_cleaned_text(source)

    assert cleaned.loc[0, "utterance"] == "  Cafe\u0301\t card  "
    assert cleaned.loc[0, "cleaned_text"] == "Café card"
    assert "cleaned_text" not in source.columns

