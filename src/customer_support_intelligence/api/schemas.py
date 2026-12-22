from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AnalysisRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("query must not be blank")
        return normalized


class SourceResponse(BaseModel):
    chunk_id: str
    source_path: str
    heading: str | None
    excerpt: str
    text: str | None = None
    similarity: float


class AnalysisResponse(BaseModel):
    intent: str
    classification_confidence: float
    answer: str
    answer_confidence: float
    abstained: bool
    sources: list[SourceResponse]
    retrieval_mode: str
    generation_mode: str
    citations: list[str]


class TicketCreate(AnalysisRequest):
    pass


class TicketUpdate(BaseModel):
    status: Literal["open", "in_progress", "resolved"] | None = None
    agent_notes: str | None = Field(default=None, max_length=4_000)

    @field_validator("agent_notes")
    @classmethod
    def normalize_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class TicketResponse(AnalysisResponse):
    id: int
    query: str
    status: Literal["open", "in_progress", "resolved"]
    agent_notes: str | None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DashboardResponse(BaseModel):
    total: int
    open: int
    in_progress: int
    resolved: int
    average_answer_confidence: float


class ErrorResponse(BaseModel):
    detail: str
    error: str
