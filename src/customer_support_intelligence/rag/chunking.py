"""Deterministic document chunking with section and source provenance."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass


MAX_CHUNK_CHARACTERS = 2_000
MAX_OVERLAP_CHARACTERS = 200
_SUPPORTED_MEDIA_TYPES = {"text/plain", "text/markdown"}
_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?)|[ \t]*)$")
_SETEXT_HEADING = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_SENTENCE_BOUNDARY = re.compile(r"""[.!?。！？]["'”’)\]]*\s+""")
_WHITESPACE = re.compile(r"\s")


@dataclass(frozen=True)
class ChunkingConfig:
    max_characters: int = MAX_CHUNK_CHARACTERS
    overlap_characters: int = MAX_OVERLAP_CHARACTERS

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_characters, bool)
            or not isinstance(self.max_characters, int)
            or not 1 <= self.max_characters <= MAX_CHUNK_CHARACTERS
        ):
            raise ValueError(
                f"max_characters must be between 1 and {MAX_CHUNK_CHARACTERS}"
            )
        if (
            isinstance(self.overlap_characters, bool)
            or not isinstance(self.overlap_characters, int)
            or not 0 <= self.overlap_characters <= MAX_OVERLAP_CHARACTERS
        ):
            raise ValueError("overlap_characters must be between 0 and 200")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: int
    revision_id: int
    source_path: str
    heading_breadcrumb: str | None
    chunk_index: int
    text: str
    character_count: int


@dataclass(frozen=True)
class _Paragraph:
    section_index: int
    heading_breadcrumb: str | None
    text: str


def _update_heading_stack(
    headings: dict[int, str],
    level: int,
    title: str,
) -> None:
    for existing_level in tuple(headings):
        if existing_level >= level:
            del headings[existing_level]
    normalized_title = " ".join(title.split())
    if normalized_title:
        headings[level] = normalized_title


def _heading_breadcrumb(headings: dict[int, str]) -> str | None:
    parts = [headings[level] for level in sorted(headings)]
    return " > ".join(parts) if parts else None


def _split_paragraphs(text: str) -> list[str]:
    return [
        paragraph.strip()
        for paragraph in re.split(r"\n[ \t]*\n+", text)
        if paragraph.strip()
    ]


def _parse_markdown(text: str) -> list[_Paragraph]:
    paragraphs: list[_Paragraph] = []
    headings: dict[int, str] = {}
    section_index = 0
    paragraph_lines: list[str] = []
    fence_character: str | None = None
    fence_length = 0

    def flush_paragraph() -> None:
        content = "\n".join(paragraph_lines).strip()
        if content:
            paragraphs.append(
                _Paragraph(
                    section_index=section_index,
                    heading_breadcrumb=_heading_breadcrumb(headings),
                    text=content,
                )
            )
        paragraph_lines.clear()

    def start_section(level: int, title: str) -> None:
        nonlocal section_index
        _update_heading_stack(headings, level, title)
        section_index += 1

    for line in text.split("\n"):
        if fence_character is not None:
            paragraph_lines.append(line)
            if re.match(
                rf"^ {{0,3}}{re.escape(fence_character)}"
                rf"{{{fence_length},}}[ \t]*$",
                line,
            ):
                fence_character = None
                fence_length = 0
            continue

        fence_match = _FENCE_OPEN.match(line)
        if fence_match is not None:
            flush_paragraph()
            paragraph_lines.append(line)
            fence = fence_match.group(1)
            fence_character = fence[0]
            fence_length = len(fence)
            continue

        atx_match = _ATX_HEADING.match(line)
        if atx_match is not None:
            flush_paragraph()
            title = atx_match.group(2) or ""
            title = re.sub(r"[ \t]+#+[ \t]*$", "", title).strip()
            start_section(len(atx_match.group(1)), title)
            continue

        setext_match = _SETEXT_HEADING.match(line)
        if setext_match is not None and paragraph_lines:
            title = " ".join(part.strip() for part in paragraph_lines).strip()
            paragraph_lines.clear()
            start_section(1 if setext_match.group(1).startswith("=") else 2, title)
            continue

        if not line.strip():
            flush_paragraph()
            continue

        paragraph_lines.append(line)

    flush_paragraph()
    return paragraphs


def _paragraphs(text: str, media_type: str) -> list[_Paragraph]:
    if media_type == "text/plain":
        return [
            _Paragraph(section_index=0, heading_breadcrumb=None, text=paragraph)
            for paragraph in _split_paragraphs(text)
        ]
    return _parse_markdown(text)


def _find_chunk_end(text: str, start: int, max_characters: int) -> int:
    limit = min(start + max_characters, len(text))
    if limit == len(text):
        return limit

    paragraph_boundary = text.rfind("\n\n", start + 1, limit + 1)
    if paragraph_boundary > start:
        return paragraph_boundary

    sentence_boundaries = list(_SENTENCE_BOUNDARY.finditer(text, start, limit))
    if sentence_boundaries:
        return sentence_boundaries[-1].end()

    if text[limit - 1].isspace() or text[limit].isspace():
        return limit

    whitespace_boundaries = list(_WHITESPACE.finditer(text, start + 1, limit))
    if whitespace_boundaries:
        return whitespace_boundaries[-1].start()

    return limit


def _find_next_start(
    text: str,
    start: int,
    end: int,
    overlap_characters: int,
) -> int:
    if overlap_characters == 0:
        return end

    chunk_length = end - start
    overlap = min(overlap_characters, chunk_length // 2)
    if overlap == 0:
        return end

    target = end - overlap
    boundary_start = max(start + 1, target - 1)
    for boundary in _WHITESPACE.finditer(text, boundary_start, end):
        next_start = boundary.end()
        if target <= next_start < end:
            return next_start
    return end


def _chunk_digest(
    document_id: int,
    revision_id: int,
    chunk_index: int,
    heading_breadcrumb: str | None,
    text: str,
) -> str:
    payload = json.dumps(
        [
            document_id,
            revision_id,
            chunk_index,
            heading_breadcrumb,
            text,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def chunk_document(
    *,
    document_id: int,
    revision_id: int,
    source_path: str,
    text: str,
    media_type: str,
    config: ChunkingConfig = ChunkingConfig(),
) -> tuple[DocumentChunk, ...]:
    """Split normalized source text using character-based size limits.

    Limits count Unicode code points in each chunk's text, not model tokens.
    """
    if (
        isinstance(document_id, bool)
        or not isinstance(document_id, int)
        or document_id < 1
    ):
        raise ValueError("document_id must be a positive integer")
    if (
        isinstance(revision_id, bool)
        or not isinstance(revision_id, int)
        or revision_id < 1
    ):
        raise ValueError("revision_id must be a positive integer")
    if not isinstance(source_path, str) or not source_path.strip():
        raise ValueError("source_path must be non-empty text")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not text.strip():
        raise ValueError("document text must not be blank")
    if not isinstance(media_type, str) or media_type not in _SUPPORTED_MEDIA_TYPES:
        raise ValueError("media_type must be text/plain or text/markdown")
    if not isinstance(config, ChunkingConfig):
        raise ValueError("config must be a ChunkingConfig")

    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = _paragraphs(normalized_text, media_type)
    sections: list[tuple[int, str | None, list[str]]] = []
    for paragraph in paragraphs:
        if not sections or sections[-1][0] != paragraph.section_index:
            sections.append(
                (
                    paragraph.section_index,
                    paragraph.heading_breadcrumb,
                    [paragraph.text],
                )
            )
        else:
            sections[-1][2].append(paragraph.text)

    chunks: list[DocumentChunk] = []
    for _, heading_breadcrumb, section_paragraphs in sections:
        section_text = "\n\n".join(section_paragraphs)
        start = 0
        while start < len(section_text):
            end = _find_chunk_end(section_text, start, config.max_characters)
            if end <= start:
                end = min(start + config.max_characters, len(section_text))

            chunk_text = section_text[start:end].strip()
            if chunk_text:
                chunk_index = len(chunks)
                chunks.append(
                    DocumentChunk(
                        chunk_id=_chunk_digest(
                            document_id,
                            revision_id,
                            chunk_index,
                            heading_breadcrumb,
                            chunk_text,
                        ),
                        document_id=document_id,
                        revision_id=revision_id,
                        source_path=source_path,
                        heading_breadcrumb=heading_breadcrumb,
                        chunk_index=chunk_index,
                        text=chunk_text,
                        character_count=len(chunk_text),
                    )
                )

            if end == len(section_text):
                break

            next_start = _find_next_start(
                section_text,
                start,
                end,
                config.overlap_characters,
            )
            start = next_start if next_start > start else end

    return tuple(chunks)
