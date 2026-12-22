from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from customer_support_intelligence.api.main import create_app
from customer_support_intelligence.config import Settings
from customer_support_intelligence.db.models import Base
from customer_support_intelligence.db.session import create_database_engine
from customer_support_intelligence.rag.service import SupportAnalysis, SupportSource


class _Service:
    def analyze(self, query, session_factory, *, top_k):
        return SupportAnalysis(
            intent="lost_or_stolen_card",
            classification_confidence=0.93,
            answer=f"Grounded response for: {query}",
            answer_confidence=0.81,
            abstained=False,
            sources=(
                SupportSource(
                    chunk_id="a" * 64,
                    source_path="demo/cards.md",
                    heading="Cards",
                    excerpt="Fictional demo guidance.",
                    text="Fictional demo guidance with complete source context.",
                    similarity=0.88,
                ),
            ),
            retrieval_mode="demo-semantic",
            generation_mode="gemini",
            citations=("a" * 64,),
        )


def _client(tmp_path, *, api_key=None):
    engine = create_database_engine(f"sqlite:///{tmp_path / 'api.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app = create_app(
        Settings(api_key=api_key),
        session_factory=factory,
        support_service=_Service(),
    )
    return TestClient(app), engine


def test_submit_list_and_resolve_ticket(tmp_path):
    client, engine = _client(tmp_path)
    try:
        submitted = client.post(
            "/api/tickets",
            json={"query": "I lost my bank card", "top_k": 3},
        )
        assert submitted.status_code == 201
        ticket = submitted.json()
        assert ticket["intent"] == "lost_or_stolen_card"
        assert ticket["sources"][0]["source_path"] == "demo/cards.md"
        assert ticket["sources"][0]["text"].endswith("complete source context.")
        assert ticket["status"] == "open"
        assert ticket["generation_mode"] == "gemini"
        assert ticket["citations"] == ["a" * 64]

        listed = client.get("/api/tickets")
        assert listed.status_code == 200
        assert [item["id"] for item in listed.json()] == [ticket["id"]]

        updated = client.patch(
            f"/api/tickets/{ticket['id']}",
            json={"status": "resolved", "agent_notes": "Replacement issued."},
        )
        assert updated.status_code == 200
        assert updated.json()["status"] == "resolved"
        assert updated.json()["agent_notes"] == "Replacement issued."

        dashboard = client.get("/api/dashboard")
        assert dashboard.status_code == 200
        assert dashboard.json()["resolved"] == 1
        assert dashboard.json()["average_answer_confidence"] == 0.81
    finally:
        engine.dispose()


def test_analysis_validates_and_secures_requests(tmp_path):
    client, engine = _client(tmp_path, api_key="portfolio-secret")
    try:
        assert client.post(
            "/api/analyze",
            json={"query": "My card is blocked"},
        ).status_code == 401

        blank = client.post(
            "/api/analyze",
            headers={"X-API-Key": "portfolio-secret"},
            json={"query": "   "},
        )
        assert blank.status_code == 422

        success = client.post(
            "/api/analyze",
            headers={"X-API-Key": "portfolio-secret"},
            json={"query": "My card is blocked"},
        )
        assert success.status_code == 200
        assert success.headers["x-content-type-options"] == "nosniff"
        assert success.json()["retrieval_mode"] == "demo-semantic"
        assert success.json()["generation_mode"] == "gemini"
        assert success.json()["citations"] == ["a" * 64]
    finally:
        engine.dispose()


def test_missing_ticket_returns_404(tmp_path):
    client, engine = _client(tmp_path)
    try:
        response = client.get("/api/tickets/999")
        assert response.status_code == 404
    finally:
        engine.dispose()
