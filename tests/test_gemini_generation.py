import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from google import genai
from google.genai.errors import APIError

from customer_support_intelligence.config import Settings
from customer_support_intelligence.rag.generation import (
    GeminiGenerationError,
    GeminiResponseGenerator,
    GroundingSource,
)


SOURCE_ID = "a" * 64


class _Models:
    def __init__(self, response_text=None, error=None):
        self.response_text = response_text
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.response_text)


class _Client:
    def __init__(self, models):
        self.models = models


def _generator(models, **settings):
    return GeminiResponseGenerator(
        Settings(gemini_api_key="backend-only-test-key", **settings),
        client=_Client(models),
    )


def _source():
    return GroundingSource(
        chunk_id=SOURCE_ID,
        source_path="demo/fictional-guide.md",
        heading="Fictional demo guidance",
        text="Fictional, non-authoritative demonstration content.",
        similarity=0.82,
    )


def test_generates_structured_answer_with_actual_retrieved_citation():
    models = _Models(
        json.dumps(
            {
                "abstain": False,
                "answer": "Please review the fictional guidance in the app.",
                "cited_source_ids": [SOURCE_ID],
            }
        )
    )
    result = _generator(models).generate(
        query="What should I do?",
        intent="lost_or_stolen_card",
        sources=(_source(),),
    )

    assert result.answer == "Please review the fictional guidance in the app."
    assert result.cited_source_ids == (SOURCE_ID,)
    assert result.abstained is False
    request = models.calls[0]
    assert request["model"] == "gemini-3.8-flash"
    assert SOURCE_ID in request["contents"]
    assert "Fictional, non-authoritative demonstration content." in request["contents"]
    assert request["config"].max_output_tokens == 384
    assert request["config"].response_mime_type == "application/json"


def test_rejects_citation_not_in_retrieved_sources():
    models = _Models(
        json.dumps(
            {
                "abstain": False,
                "answer": "Unsupported answer.",
                "cited_source_ids": ["b" * 64],
            }
        )
    )

    with pytest.raises(GeminiGenerationError, match="citation"):
        _generator(models).generate(
            query="Question",
            intent="unknown",
            sources=(_source(),),
        )


def test_abstention_discards_model_answer_and_citations():
    models = _Models(
        json.dumps(
            {
                "abstain": True,
                "answer": "This must not be surfaced.",
                "cited_source_ids": [SOURCE_ID],
            }
        )
    )
    result = _generator(models).generate(
        query="Question",
        intent="unknown",
        sources=(_source(),),
    )

    assert result.answer == ""
    assert result.cited_source_ids == ()
    assert result.abstained is True


def test_does_not_create_client_without_retrieved_sources():
    generator = GeminiResponseGenerator(Settings())

    with pytest.raises(ValueError, match="without retrieved evidence"):
        generator.generate(query="Question", intent="unknown", sources=())


def test_missing_credentials_is_explicit():
    generator = GeminiResponseGenerator(Settings())

    with pytest.raises(GeminiGenerationError) as caught:
        generator.generate(
            query="Question",
            intent="unknown",
            sources=(_source(),),
        )

    assert caught.value.code == "missing_credentials"


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (APIError(401, {"error": {"message": "unauthorized"}}), "invalid_credentials"),
        (
            APIError(400, {"error": {"message": "API key is not valid"}}),
            "invalid_credentials",
        ),
        (APIError(429, {"error": {"message": "limited"}}), "rate_limited"),
        (TimeoutError(), "timeout"),
        (httpx.ReadTimeout("read timed out"), "timeout"),
    ],
)
def test_provider_failures_are_mapped_without_exposing_provider_details(
    error, expected_code
):
    models = _Models(error=error)
    with pytest.raises(GeminiGenerationError) as caught:
        _generator(models).generate(
            query="Question",
            intent="unknown",
            sources=(_source(),),
        )

    assert caught.value.code == expected_code
    assert "backend-only-test-key" not in str(caught.value)


@pytest.mark.parametrize(
    ("first_status", "expected_calls", "expected_error"),
    [
        (500, 2, None),
        (502, 2, None),
        (503, 2, None),
        (504, 2, None),
        (400, 1, "provider_error"),
        (401, 1, "invalid_credentials"),
        (403, 1, "invalid_credentials"),
        (429, 1, "rate_limited"),
    ],
)
def test_provider_retries_only_transient_http_errors(
    first_status, expected_calls, expected_error, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(
                first_status,
                json={
                    "error": {
                        "code": first_status,
                        "message": "fictional-sensitive-provider-detail",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "abstain": False,
                                            "answer": "Fictional guidance.",
                                            "cited_source_ids": [SOURCE_ID],
                                        }
                                    )
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    original_client = genai.Client
    transport = httpx.MockTransport(handle)
    http_client = httpx.Client(transport=transport)

    def create_client(*, api_key, http_options):
        http_options.httpx_client = http_client
        return original_client(api_key=api_key, http_options=http_options)

    monkeypatch.setattr(genai, "Client", create_client)
    generator = GeminiResponseGenerator(Settings(gemini_api_key="test-key"))
    try:
        if expected_error is None:
            result = generator.generate(
                query="Question", intent="unknown", sources=(_source(),)
            )
            assert result.cited_source_ids == (SOURCE_ID,)
        else:
            with pytest.raises(GeminiGenerationError) as caught:
                generator.generate(
                    query="Question", intent="unknown", sources=(_source(),)
                )
            assert caught.value.code == expected_error
        assert len(calls) == expected_calls
        assert "fictional-sensitive-provider-detail" not in caplog.text
    finally:
        http_client.close()
