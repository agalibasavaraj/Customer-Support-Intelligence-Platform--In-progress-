"""Deterministic document chunking with section and source provenance."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol


MAX_CHUNK_CHARACTERS = 2_000
MAX_OVERLAP_CHARACTERS = 200
MAX_CHUNK_TOKENS = 450
MAX_OVERLAP_TOKENS = 50
_SUPPORTED_MEDIA_TYPES = {"text/plain", "text/markdown"}
_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?)|[ \t]*)$")
_SETEXT_HEADING = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_SENTENCE_BOUNDARY = re.compile(r"""[.!?。！？]["'”’)\]]*\s+""")
_WHITESPACE = re.compile(r"\s")


class TokenEncoding(Protocol):
    ids: Sequence[int]
    attention_mask: Sequence[int]
    offsets: Sequence[tuple[int, int]]
    special_tokens_mask: Sequence[int]


class TextTokenizer(Protocol):
    def encode(self, text: str) -> TokenEncoding: ...


@dataclass(frozen=True)
class ChunkingConfig:
    max_characters: int = MAX_CHUNK_CHARACTERS
    overlap_characters: int = MAX_OVERLAP_CHARACTERS
    max_tokens: int | None = None
    overlap_tokens: int = 0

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
        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or not 3 <= self.max_tokens <= MAX_CHUNK_TOKENS
        ):
            raise ValueError(f"max_tokens must be between 3 and {MAX_CHUNK_TOKENS}")
        if (
            isinstance(self.overlap_tokens, bool)
            or not isinstance(self.overlap_tokens, int)
            or not 0 <= self.overlap_tokens <= MAX_OVERLAP_TOKENS
        ):
            raise ValueError("overlap_tokens must be between 0 and 50")
        if self.max_tokens is None and self.overlap_tokens != 0:
            raise ValueError("overlap_tokens requires max_tokens")
        if self.max_tokens is not None and self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be less than max_tokens")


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
    token_count: int | None = None


@dataclass(frozen=True)
class _Paragraph:
    section_index: int
    heading_breadcrumb: str | None
    text: str


@dataclass(frozen=True)
class _TokenChunk:
    source_start: int
    source_end: int
    text: str
    token_count: int
    encoding: TokenEncoding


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


def _encoding_token_count(encoding: TokenEncoding, text: str) -> int:
    sequences = (
        encoding.ids,
        encoding.attention_mask,
        encoding.offsets,
        encoding.special_tokens_mask,
    )
    if any(
        not isinstance(values, Sequence) or isinstance(values, (str, bytes))
        for values in sequences
    ):
        raise ValueError("Tokenizer returned non-sequence encoding fields")

    lengths = {
        len(values) for values in sequences
    }
    if len(lengths) != 1:
        raise ValueError("Tokenizer returned inconsistent encoding lengths")

    previous_start = -1
    previous_end = -1
    for token_id, offset, attended, special in zip(
        encoding.ids,
        encoding.offsets,
        encoding.attention_mask,
        encoding.special_tokens_mask,
    ):
        if (
            isinstance(token_id, bool)
            or not isinstance(token_id, Integral)
            or token_id < 0
        ):
            raise ValueError("Tokenizer returned an invalid token ID")
        if any(
            isinstance(mask, bool)
            or not isinstance(mask, Integral)
            or mask not in (0, 1)
            for mask in (attended, special)
        ):
            raise ValueError("Tokenizer returned invalid token masks")
        if (
            not isinstance(offset, Sequence)
            or isinstance(offset, (str, bytes))
            or len(offset) != 2
        ):
            raise ValueError("Tokenizer returned a malformed token offset")
        start, end = offset
        if any(
            isinstance(position, bool) or not isinstance(position, Integral)
            for position in (start, end)
        ):
            raise ValueError("Tokenizer returned non-integer token offsets")
        if not 0 <= start <= end <= len(text):
            raise ValueError("Tokenizer returned offsets outside the input text")
        if attended and not special:
            if start == end:
                raise ValueError("Tokenizer returned a content token without an offset")
            if start < previous_start or end < previous_end:
                raise ValueError("Tokenizer returned content offsets out of order")
            previous_start = start
            previous_end = end

    return sum(encoding.attention_mask)


def _content_tokens(encoding: TokenEncoding) -> list[tuple[int, int, int]]:
    return [
        (token_id, start, end)
        for token_id, (start, end), attended, special in zip(
            encoding.ids,
            encoding.offsets,
            encoding.attention_mask,
            encoding.special_tokens_mask,
        )
        if attended and not special and end > start
    ]


def _token_limited_end(
    text: str,
    start: int,
    config: ChunkingConfig,
    tokenizer: TextTokenizer,
) -> int:
    assert config.max_tokens is not None
    char_end = min(start + config.max_characters, len(text))
    candidate = text[start:char_end]
    encoding = tokenizer.encode(candidate)
    token_count = _encoding_token_count(encoding, candidate)
    if token_count <= config.max_tokens:
        return _find_chunk_end(text, start, char_end - start)

    special_count = sum(
        attended and special
        for attended, special in zip(
            encoding.attention_mask, encoding.special_tokens_mask
        )
    )
    tokens = _content_tokens(encoding)
    if token_count != special_count + len(tokens):
        raise ValueError("Tokenizer returned content tokens without usable offsets")
    allowed_content_tokens = config.max_tokens - special_count
    if allowed_content_tokens <= 0 or len(tokens) < allowed_content_tokens:
        raise ValueError("Tokenizer cannot provide a safe token boundary")

    token_end = tokens[allowed_content_tokens - 1][2]
    if token_end <= 0:
        raise ValueError("Tokenizer returned no usable content offsets")
    preferred_end = _find_chunk_end(candidate, 0, token_end)
    return start + (preferred_end if preferred_end > 0 else token_end)


def _trimmed_source_span(text: str, start: int, end: int) -> tuple[str, int, int]:
    raw = text[start:end]
    chunk_text = raw.strip()
    if not chunk_text:
        return "", start, start
    leading = len(raw) - len(raw.lstrip())
    trailing = len(raw) - len(raw.rstrip())
    return chunk_text, start + leading, end - trailing


def _build_token_chunk(
    text: str,
    start: int,
    config: ChunkingConfig,
    tokenizer: TextTokenizer,
) -> _TokenChunk:
    end = _token_limited_end(text, start, config, tokenizer)
    while True:
        chunk_text, source_start, source_end = _trimmed_source_span(text, start, end)
        if not chunk_text:
            raise ValueError("Tokenizer chunking encountered an empty window")
        encoding = tokenizer.encode(chunk_text)
        token_count = _encoding_token_count(encoding, chunk_text)
        if token_count <= config.max_tokens:
            return _TokenChunk(
                source_start=source_start,
                source_end=source_end,
                text=chunk_text,
                token_count=token_count,
                encoding=encoding,
            )

        shorter_end = _token_limited_end(chunk_text, 0, config, tokenizer)
        new_end = source_start + shorter_end
        if new_end <= source_start or new_end >= end:
            raise ValueError("Tokenizer could not produce a chunk within max_tokens")
        end = new_end


def _next_token_chunk_start(
    text: str,
    chunk: _TokenChunk,
    overlap_tokens: int,
) -> int:
    if overlap_tokens == 0:
        return chunk.source_end
    tokens = _content_tokens(chunk.encoding)
    overlap = min(overlap_tokens, len(tokens) // 2)
    if overlap == 0:
        return chunk.source_end

    target = chunk.source_start + tokens[-overlap][1]
    boundary_start = max(chunk.source_start + 1, target - 1)
    for boundary in _WHITESPACE.finditer(text, boundary_start, chunk.source_end):
        next_start = boundary.end()
        if target <= next_start < chunk.source_end:
            return next_start
    return chunk.source_end


def _shared_token_overlap(previous: _TokenChunk, current: _TokenChunk) -> int:
    previous_tokens = [
        (token_id, previous.source_start + start, previous.source_start + end)
        for token_id, start, end in _content_tokens(previous.encoding)
    ]
    current_tokens = [
        (token_id, current.source_start + start, current.source_start + end)
        for token_id, start, end in _content_tokens(current.encoding)
    ]
    maximum = min(len(previous_tokens), len(current_tokens))
    for count in range(maximum, 0, -1):
        if previous_tokens[-count:] == current_tokens[:count]:
            return count
    return 0


def _next_whitespace_start(text: str, start: int, limit: int) -> int | None:
    for boundary in _WHITESPACE.finditer(text, start, limit):
        next_start = boundary.end()
        if start < next_start < limit:
            return next_start
    return None


def _tokenized_section_chunks(
    text: str,
    config: ChunkingConfig,
    tokenizer: TextTokenizer,
) -> list[_TokenChunk]:
    chunks: list[_TokenChunk] = []
    start = 0
    while start < len(text):
        chunk = _build_token_chunk(text, start, config, tokenizer)
        if chunks:
            previous = chunks[-1]
            while (
                _shared_token_overlap(previous, chunk) > config.overlap_tokens
                or (
                    chunk.source_end <= previous.source_end
                    and previous.source_end < len(text)
                )
            ):
                if previous.source_end <= start:
                    next_start = previous.source_end
                else:
                    next_start = _next_whitespace_start(
                        text,
                        start,
                        previous.source_end,
                    )
                    next_start = (
                        next_start
                        if next_start is not None
                        else previous.source_end
                    )
                if next_start <= start:
                    raise ValueError(
                        "Tokenizer overlap could not be reduced without "
                        "skipping source text"
                    )
                start = next_start
                if start >= len(text):
                    break
                chunk = _build_token_chunk(text, start, config, tokenizer)
            if start >= len(text):
                break

        chunks.append(chunk)
        if chunk.source_end >= len(text):
            break
        next_start = _next_token_chunk_start(
            text,
            chunk,
            config.overlap_tokens,
        )
        start = next_start if next_start > chunk.source_start else chunk.source_end

    return chunks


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
    tokenizer: TextTokenizer | None = None,
) -> tuple[DocumentChunk, ...]:
    """Split source text using character limits and optional model-token limits.

    Character limits count Unicode code points. Token limits include tokenizer-
    added special tokens and require offsets from the model's inference tokenizer.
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
    if config.max_tokens is not None and (
        tokenizer is None or not callable(getattr(tokenizer, "encode", None))
    ):
        raise ValueError("token-aware chunking requires a tokenizer")
    if config.max_tokens is None and tokenizer is not None:
        raise ValueError("tokenizer requires max_tokens in the chunking config")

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
        if config.max_tokens is not None:
            assert tokenizer is not None
            for token_chunk in _tokenized_section_chunks(
                section_text,
                config,
                tokenizer,
            ):
                chunk_index = len(chunks)
                chunks.append(
                    DocumentChunk(
                        chunk_id=_chunk_digest(
                            document_id,
                            revision_id,
                            chunk_index,
                            heading_breadcrumb,
                            token_chunk.text,
                        ),
                        document_id=document_id,
                        revision_id=revision_id,
                        source_path=source_path,
                        heading_breadcrumb=heading_breadcrumb,
                        chunk_index=chunk_index,
                        text=token_chunk.text,
                        character_count=len(token_chunk.text),
                        token_count=token_chunk.token_count,
                    )
                )
            continue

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
