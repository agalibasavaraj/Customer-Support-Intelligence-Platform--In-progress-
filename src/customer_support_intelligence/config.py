from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_URL = f"sqlite:///{(PROJECT_ROOT / 'data' / 'customer_support.db').as_posix()}"
DEFAULT_MODEL_VERSION = "1.0.1"


@dataclass(frozen=True)
class Settings:
    database_url: str = DEFAULT_DATABASE_URL
    data_dir: Path = PROJECT_ROOT / "data"
    model_dir: Path = PROJECT_ROOT / "models"
    model_version: str = DEFAULT_MODEL_VERSION
    api_key: str | None = None
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    )
    retrieval_top_k: int = 3
    retrieval_min_similarity: float = 0.66
    classification_min_confidence: float = 0.45
    fastembed_cache_dir: Path | None = None
    allow_embedding_download: bool = False
    knowledge_base_dir: Path = PROJECT_ROOT / "knowledge_base"
    demo_fallback_enabled: bool = False
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = "gemini-3.8-flash"
    gemini_timeout_seconds: int = 90
    gemini_max_output_tokens: int = 384
    gemini_max_context_characters: int = 12_000

    @classmethod
    def from_environment(cls) -> "Settings":
        environment = {
            key: value
            for key, value in dotenv_values(PROJECT_ROOT / ".env").items()
            if value is not None
        }
        environment.update(os.environ)
        cors_value = environment.get("CSI_CORS_ORIGINS")
        cors_origins = (
            tuple(origin.strip() for origin in cors_value.split(",") if origin.strip())
            if cors_value
            else cls.cors_origins
        )
        cache_value = environment.get("FASTEMBED_CACHE_PATH")
        return cls(
            database_url=environment.get("CSI_DATABASE_URL", DEFAULT_DATABASE_URL),
            data_dir=Path(environment.get("CSI_DATA_DIR", PROJECT_ROOT / "data")),
            model_dir=Path(environment.get("CSI_MODEL_DIR", PROJECT_ROOT / "models")),
            model_version=environment.get("CSI_MODEL_VERSION", DEFAULT_MODEL_VERSION),
            api_key=environment.get("CSI_API_KEY") or None,
            cors_origins=cors_origins,
            retrieval_top_k=int(environment.get("CSI_RETRIEVAL_TOP_K", "3")),
            retrieval_min_similarity=float(
                environment.get("CSI_RETRIEVAL_MIN_SIMILARITY", "0.66")
            ),
            classification_min_confidence=float(
                environment.get("CSI_CLASSIFICATION_MIN_CONFIDENCE", "0.45")
            ),
            fastembed_cache_dir=Path(cache_value) if cache_value else None,
            allow_embedding_download=environment.get(
                "CSI_ALLOW_EMBEDDING_DOWNLOAD", ""
            ).lower()
            in {"1", "true", "yes"},
            knowledge_base_dir=Path(
                environment.get(
                    "CSI_KNOWLEDGE_BASE_DIR",
                    PROJECT_ROOT / "knowledge_base",
                )
            ),
            demo_fallback_enabled=environment.get(
                "CSI_DEMO_FALLBACK_ENABLED", ""
            ).lower()
            in {"1", "true", "yes"},
            gemini_api_key=environment.get("GEMINI_API_KEY") or None,
            gemini_model=environment.get(
                "GEMINI_MODEL",
                "gemini-3.8-flash",
            ),
            gemini_timeout_seconds=int(
                environment.get("GEMINI_TIMEOUT_SECONDS", "90")
            ),
            gemini_max_output_tokens=int(
                environment.get("GEMINI_MAX_OUTPUT_TOKENS", "384")
            ),
            gemini_max_context_characters=int(
                environment.get("GEMINI_MAX_CONTEXT_CHARACTERS", "12000")
            ),
        )

    def __post_init__(self) -> None:
        if self.retrieval_top_k < 1 or self.retrieval_top_k > 10:
            raise ValueError("CSI_RETRIEVAL_TOP_K must be between 1 and 10")
        if not 0.0 <= self.retrieval_min_similarity <= 1.0:
            raise ValueError("CSI_RETRIEVAL_MIN_SIMILARITY must be between 0 and 1")
        if not 0.0 <= self.classification_min_confidence <= 1.0:
            raise ValueError("CSI_CLASSIFICATION_MIN_CONFIDENCE must be between 0 and 1")
        if not isinstance(self.gemini_model, str) or not self.gemini_model.strip():
            raise ValueError("GEMINI_MODEL must be non-empty text")
        if not 1 <= self.gemini_timeout_seconds <= 120:
            raise ValueError("GEMINI_TIMEOUT_SECONDS must be between 1 and 120")
        if not 64 <= self.gemini_max_output_tokens <= 2048:
            raise ValueError("GEMINI_MAX_OUTPUT_TOKENS must be between 64 and 2048")
        if not 1_000 <= self.gemini_max_context_characters <= 32_000:
            raise ValueError(
                "GEMINI_MAX_CONTEXT_CHARACTERS must be between 1000 and 32000"
            )

