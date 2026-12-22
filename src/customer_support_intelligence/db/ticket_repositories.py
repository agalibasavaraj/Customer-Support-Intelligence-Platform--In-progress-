from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from customer_support_intelligence.db.models import SupportTicketRecord


def _source_records(value: str) -> list[dict[str, Any]]:
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("Stored ticket sources are not a list")
    return [item for item in parsed if isinstance(item, dict)]


def _citation_records(value: str) -> list[str]:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or any(
        not isinstance(item, str) for item in parsed
    ):
        raise ValueError("Stored ticket citations are invalid")
    return parsed


def ticket_to_dict(ticket: SupportTicketRecord) -> dict[str, Any]:
    return {
        "id": ticket.id,
        "query": ticket.query,
        "intent": ticket.intent,
        "classification_confidence": ticket.classification_confidence,
        "answer": ticket.answer,
        "answer_confidence": ticket.answer_confidence,
        "abstained": ticket.abstained,
        "retrieval_mode": ticket.retrieval_mode,
        "generation_mode": ticket.generation_mode,
        "citations": _citation_records(ticket.citations_json),
        "sources": _source_records(ticket.sources_json),
        "status": ticket.status,
        "agent_notes": ticket.agent_notes,
        "created_at": ticket.created_at,
        "updated_at": ticket.updated_at,
    }


def create_ticket(
    session: Session,
    *,
    query: str,
    intent: str,
    classification_confidence: float,
    answer: str,
    answer_confidence: float,
    abstained: bool,
    retrieval_mode: str,
    generation_mode: str,
    citations_json: str,
    sources_json: str,
) -> SupportTicketRecord:
    with session.begin():
        ticket = SupportTicketRecord(
            query=query,
            intent=intent,
            classification_confidence=classification_confidence,
            answer=answer,
            answer_confidence=answer_confidence,
            abstained=abstained,
            retrieval_mode=retrieval_mode,
            generation_mode=generation_mode,
            citations_json=citations_json,
            sources_json=sources_json,
        )
        session.add(ticket)
        session.flush()
        session.refresh(ticket)
        return ticket


def list_tickets(
    session: Session,
    *,
    limit: int = 50,
    status: str | None = None,
) -> tuple[SupportTicketRecord, ...]:
    statement = select(SupportTicketRecord).order_by(
        SupportTicketRecord.created_at.desc(),
        SupportTicketRecord.id.desc(),
    )
    if status is not None:
        statement = statement.where(SupportTicketRecord.status == status)
    statement = statement.limit(limit)
    with session.begin():
        return tuple(session.scalars(statement))


def get_ticket(session: Session, ticket_id: int) -> SupportTicketRecord | None:
    with session.begin():
        return session.get(SupportTicketRecord, ticket_id)


def update_ticket(
    session: Session,
    ticket_id: int,
    *,
    status: str | None = None,
    agent_notes: str | None = None,
) -> SupportTicketRecord | None:
    with session.begin():
        ticket = session.get(SupportTicketRecord, ticket_id)
        if ticket is None:
            return None
        if status is not None:
            ticket.status = status
        if agent_notes is not None:
            ticket.agent_notes = agent_notes
        ticket.updated_at = datetime.now().astimezone()
        session.flush()
        session.refresh(ticket)
        return ticket


def dashboard_metrics(session: Session) -> dict[str, int | float]:
    statement = select(
        func.count(SupportTicketRecord.id),
        func.count(case((SupportTicketRecord.status == "open", 1))),
        func.count(case((SupportTicketRecord.status == "in_progress", 1))),
        func.count(case((SupportTicketRecord.status == "resolved", 1))),
        func.avg(SupportTicketRecord.answer_confidence),
    )
    with session.begin():
        row = session.execute(statement).one()
    return {
        "total": int(row[0] or 0),
        "open": int(row[1] or 0),
        "in_progress": int(row[2] or 0),
        "resolved": int(row[3] or 0),
        "average_answer_confidence": float(row[4] or 0.0),
    }
