from __future__ import annotations

import hmac
import json
import logging
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from customer_support_intelligence.api.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    DashboardResponse,
    ErrorResponse,
    TicketCreate,
    TicketResponse,
    TicketUpdate,
)
from customer_support_intelligence.config import Settings
from customer_support_intelligence.db.session import create_session_factory
from customer_support_intelligence.db.ticket_repositories import (
    create_ticket,
    dashboard_metrics,
    get_ticket,
    list_tickets,
    ticket_to_dict,
    update_ticket,
)
from customer_support_intelligence.rag.service import (
    SupportAnalysis,
    SupportAnalysisError,
    SupportIntelligenceService,
    sources_to_json,
)


logger = logging.getLogger(__name__)


def _analysis_payload(analysis: SupportAnalysis) -> dict:
    return {
        "intent": analysis.intent,
        "classification_confidence": analysis.classification_confidence,
        "answer": analysis.answer,
        "answer_confidence": analysis.answer_confidence,
        "abstained": analysis.abstained,
        "sources": [source.__dict__ for source in analysis.sources],
        "retrieval_mode": analysis.retrieval_mode,
        "generation_mode": analysis.generation_mode,
        "citations": list(analysis.citations),
    }


def create_app(
    settings: Settings | None = None,
    *,
    session_factory: sessionmaker[Session] | None = None,
    support_service: SupportIntelligenceService | None = None,
) -> FastAPI:
    resolved_settings = settings or Settings.from_environment()
    resolved_factory = session_factory or create_session_factory(
        resolved_settings.database_url
    )
    resolved_service = support_service or SupportIntelligenceService(resolved_settings)

    application = FastAPI(
        title="Customer Support Intelligence API",
        version="1.0.0",
        description=(
            "Ticket classification and grounded, source-attributed support "
            "response assistance."
        ),
    )
    application.state.settings = resolved_settings
    application.state.session_factory = resolved_factory
    application.state.support_service = resolved_service

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @application.middleware("http")
    async def request_guards(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > 64 * 1024:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body exceeds 64 KB", "error": "too_large"},
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    def require_api_key(
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> None:
        configured = resolved_settings.api_key
        if configured is None:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, configured):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    secured = Depends(require_api_key)

    @application.exception_handler(SupportAnalysisError)
    async def analysis_error_handler(
        _request: Request,
        exc: SupportAnalysisError,
    ) -> JSONResponse:
        logger.error("Support analysis is unavailable: %s", exc)
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "error": exc.code},
        )

    @application.exception_handler(ValueError)
    async def value_error_handler(
        _request: Request,
        exc: ValueError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error": "invalid_request"},
        )

    @application.exception_handler(SQLAlchemyError)
    async def database_error_handler(
        _request: Request,
        exc: SQLAlchemyError,
    ) -> JSONResponse:
        logger.exception("Database operation failed", exc_info=exc)
        return JSONResponse(
            status_code=503,
            content={
                "detail": "The data store is temporarily unavailable",
                "error": "database_unavailable",
            },
        )

    @application.get("/api/health", tags=["system"])
    def health() -> dict[str, str | bool]:
        database_ready = True
        try:
            with resolved_factory() as session:
                session.execute(text("SELECT 1"))
        except SQLAlchemyError:
            database_ready = False
        return {"status": "ok" if database_ready else "degraded", "database": database_ready}

    @application.post(
        "/api/analyze",
        response_model=AnalysisResponse,
        responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        dependencies=[secured],
        tags=["intelligence"],
    )
    def analyze(payload: AnalysisRequest) -> AnalysisResponse:
        analysis = resolved_service.analyze(
            payload.query,
            resolved_factory,
            top_k=payload.top_k,
        )
        return AnalysisResponse(**_analysis_payload(analysis))

    @application.post(
        "/api/tickets",
        response_model=TicketResponse,
        status_code=201,
        dependencies=[secured],
        tags=["tickets"],
    )
    def submit_ticket(payload: TicketCreate) -> TicketResponse:
        analysis = resolved_service.analyze(
            payload.query,
            resolved_factory,
            top_k=payload.top_k,
        )
        with resolved_factory() as session:
            ticket = create_ticket(
                session,
                query=payload.query,
                intent=analysis.intent,
                classification_confidence=analysis.classification_confidence,
                answer=analysis.answer,
                answer_confidence=analysis.answer_confidence,
                abstained=analysis.abstained,
                retrieval_mode=analysis.retrieval_mode,
                generation_mode=analysis.generation_mode,
                citations_json=json.dumps(
                    list(analysis.citations),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                sources_json=sources_to_json(analysis.sources),
            )
            response = ticket_to_dict(ticket)
        return TicketResponse(**response)

    @application.get(
        "/api/tickets",
        response_model=list[TicketResponse],
        dependencies=[secured],
        tags=["tickets"],
    )
    def tickets(
        status: Literal["open", "in_progress", "resolved"] | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=100),
    ) -> list[TicketResponse]:
        with resolved_factory() as session:
            records = list_tickets(session, limit=limit, status=status)
            payloads = [ticket_to_dict(record) for record in records]
        return [TicketResponse(**payload) for payload in payloads]

    @application.patch(
        "/api/tickets/{ticket_id}",
        response_model=TicketResponse,
        dependencies=[secured],
        tags=["tickets"],
    )
    def change_ticket(ticket_id: int, payload: TicketUpdate) -> TicketResponse:
        if payload.status is None and payload.agent_notes is None:
            raise HTTPException(
                status_code=422,
                detail="Provide status or agent_notes",
            )
        with resolved_factory() as session:
            ticket = update_ticket(
                session,
                ticket_id,
                status=payload.status,
                agent_notes=payload.agent_notes,
            )
            if ticket is None:
                raise HTTPException(status_code=404, detail="Ticket not found")
            response = ticket_to_dict(ticket)
        return TicketResponse(**response)

    @application.get(
        "/api/tickets/{ticket_id}",
        response_model=TicketResponse,
        dependencies=[secured],
        tags=["tickets"],
    )
    def read_ticket(ticket_id: int) -> TicketResponse:
        with resolved_factory() as session:
            ticket = get_ticket(session, ticket_id)
            if ticket is None:
                raise HTTPException(status_code=404, detail="Ticket not found")
            response = ticket_to_dict(ticket)
        return TicketResponse(**response)

    @application.get(
        "/api/dashboard",
        response_model=DashboardResponse,
        dependencies=[secured],
        tags=["dashboard"],
    )
    def dashboard() -> DashboardResponse:
        with resolved_factory() as session:
            return DashboardResponse(**dashboard_metrics(session))

    return application


app = create_app()
