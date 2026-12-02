import pytest

from customer_support_intelligence.ml.predict import predict_intents


@pytest.mark.parametrize(
    ("texts", "error"),
    [
        ([], ValueError),
        ("an utterance", TypeError),
        (["   "], ValueError),
        ([None], TypeError),
    ],
)
def test_prediction_rejects_invalid_inputs(texts, error):
    with pytest.raises(error):
        predict_intents(None, texts)

